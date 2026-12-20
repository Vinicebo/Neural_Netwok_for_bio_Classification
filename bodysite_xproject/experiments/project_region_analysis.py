#!/usr/bin/env python3
"""
Project x region confounding analysis for the Human Microbiome Compendium.

Implements the five steps Prof. Gail Rosen asked for (email of 2026-12-08):

  1. Project x geographic-region contingency table (rows = projects,
     columns = regions, cells = number of samples).
  2. Percentage of projects whose samples all come from a single region.
  3. Accuracy and balanced accuracy of predicting each sample's region from
     its project's majority region:  acc = sum_p max_r n_pr / N.
     (Also F1 and macro F1, as agreed in the Dec 8 meeting, and a
     project-level bootstrap for the standard deviation.)
  4. Uncertainty coefficient U(R|P) = I(P;R) / H(R), with a permutation test
     that shuffles region labels among samples while keeping each sample's
     project fixed (1,000-10,000 permutations).
  5. Heatmap of the geographic composition of each project.

Input: one table with one row per sample and (at least) a project column
and a region column. CSV, TSV, TXT and .gz versions of these are accepted.
The Compendium's sample metadata works directly; so does any table you
exported from your own pipeline (e.g. the 37,378 samples used for the
DEBIAS-M runs).

Usage
-----
    python project_region_analysis.py METADATA.tsv --out results/

    # choose columns explicitly if auto-detection picks the wrong ones
    python project_region_analysis.py METADATA.tsv --project-col project \
        --region-col region --out results/

    # restrict to exactly the samples used in the experiments
    python project_region_analysis.py METADATA.tsv --samples my_samples.txt \
        --sample-col sample --out results/

    # check the code on synthetic data with known answers
    python project_region_analysis.py --self-test

Outputs (in --out)
------------------
    contingency_table.csv        projects x regions sample counts
    project_summary.csv          per-project size, majority region, purity
    region_summary.csv           per-region samples, projects, recall/precision/F1
    summary.json                 every number below, machine-readable
    summary.md                   short write-up of the numbers
    heatmap_all_projects.png     composition of every project (row-normalised)
    heatmap_mixed_projects.png   only the projects with more than one region
    permutation_null.png         null distributions of U and accuracy

Requires numpy, pandas, matplotlib.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Column names tried, in order, when --project-col / --region-col are not given.
PROJECT_CANDIDATES = ["project", "bioproject", "study", "project_id",
                      "study_id", "srp", "study_accession"]
REGION_CANDIDATES = ["region", "world_region", "geo_region", "sdg_region",
                     "geographic_region", "continent"]
SAMPLE_CANDIDATES = ["sample", "srs", "sample_id", "srr", "run", "#SampleID",
                     "sampleid"]
MISSING_REGION = {"", "na", "nan", "none", "unknown", "missing",
                  "not applicable", "not provided", "null"}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    name = path.name.lower().removesuffix(".gz")
    sep = "," if name.endswith(".csv") else "\t"
    return pd.read_csv(path, sep=sep, dtype=str, low_memory=False)


def pick_column(df: pd.DataFrame, given: str | None, candidates: list[str],
                what: str) -> str:
    if given:
        if given not in df.columns:
            sys.exit(f"Column '{given}' not found. Columns: {list(df.columns)}")
        return given
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    sys.exit(f"Could not find a {what} column. Pass it with --{what}-col. "
             f"Columns: {list(df.columns)}")


def load(args) -> tuple[pd.DataFrame, dict]:
    df = read_table(Path(args.metadata))
    pcol = pick_column(df, args.project_col, PROJECT_CANDIDATES, "project")
    rcol = pick_column(df, args.region_col, REGION_CANDIDATES, "region")
    info = {"input_file": str(args.metadata), "project_column": pcol,
            "region_column": rcol, "rows_in_file": int(len(df))}

    if args.samples:
        scol = pick_column(df, args.sample_col, SAMPLE_CANDIDATES, "sample")
        keep = {s.strip() for s in Path(args.samples).read_text().split()
                if s.strip()}
        df = df[df[scol].isin(keep)]
        info.update(sample_column=scol, sample_list=str(args.samples),
                    samples_in_list=len(keep), samples_matched=int(len(df)))

    region = df[rcol].fillna("").str.strip()
    missing = region.str.lower().isin(MISSING_REGION)
    project = df[pcol].fillna("").str.strip()
    no_project = project.eq("")
    info["dropped_missing_region"] = int(missing.sum())
    info["dropped_missing_project"] = int((no_project & ~missing).sum())
    out = pd.DataFrame({"project": project, "region": region})[~missing & ~no_project]

    if args.min_project_size > 1:
        sizes = out["project"].map(out["project"].value_counts())
        info["dropped_small_projects_samples"] = int((sizes < args.min_project_size).sum())
        out = out[sizes >= args.min_project_size]
    return out.reset_index(drop=True), info


# --------------------------------------------------------------------------
# Core statistics
# --------------------------------------------------------------------------
def entropy_bits(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_information_bits(table: np.ndarray) -> float:
    """I(P;R) in bits from a projects x regions count table."""
    n = table.sum()
    pr = table / n
    pp = pr.sum(axis=1, keepdims=True)
    rr = pr.sum(axis=0, keepdims=True)
    nz = pr > 0
    return float((pr[nz] * np.log2(pr[nz] / (pp @ rr)[nz])).sum())


def majority_prediction_metrics(table: np.ndarray) -> dict:
    """Predict every sample's region as its project's majority region.

    Ties inside a project go to the region that comes first in column order
    (columns are sorted by total size, so ties go to the larger region).
    """
    n = table.sum()
    k = table.shape[1]
    maj = table.argmax(axis=1)                       # majority region per project
    correct = table[np.arange(len(table)), maj]      # n_{p, maj(p)}
    acc = correct.sum() / n

    # confusion matrix: true region (rows) x predicted region (cols)
    conf = np.zeros((k, k))
    for p, r_hat in enumerate(maj):
        conf[:, r_hat] += table[p]
    support = conf.sum(axis=1)
    predicted = conf.sum(axis=0)
    tp = np.diag(conf)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    present = support > 0
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "per_region_recall": recall, "per_region_precision": precision,
        "per_region_f1": f1, "confusion": conf,
    }


def build_indices(df: pd.DataFrame):
    regions = df["region"].value_counts().index.tolist()     # largest first
    projects = df["project"].unique().tolist()
    r_idx = df["region"].map({r: i for i, r in enumerate(regions)}).to_numpy()
    p_idx = df["project"].map({p: i for i, p in enumerate(projects)}).to_numpy()
    return projects, regions, p_idx, r_idx


def table_from_indices(p_idx, r_idx, n_proj, n_reg) -> np.ndarray:
    return np.bincount(p_idx * n_reg + r_idx,
                       minlength=n_proj * n_reg).reshape(n_proj, n_reg)


def permutation_test(p_idx, r_idx, n_proj, n_reg, n_perm, seed):
    """Shuffle region labels among samples, keep project assignments fixed."""
    rng = np.random.default_rng(seed)
    h_r = entropy_bits(np.bincount(r_idx, minlength=n_reg))  # unchanged by shuffling
    u_null = np.empty(n_perm)
    acc_null = np.empty(n_perm)
    bal_null = np.empty(n_perm)
    r = r_idx.copy()
    for b in range(n_perm):
        rng.shuffle(r)
        t = table_from_indices(p_idx, r, n_proj, n_reg)
        u_null[b] = mutual_information_bits(t) / h_r
        m = majority_prediction_metrics(t)
        acc_null[b] = m["accuracy"]
        bal_null[b] = m["balanced_accuracy"]
    return u_null, acc_null, bal_null


def project_bootstrap(table: np.ndarray, n_boot: int, seed: int) -> dict:
    """Resample projects with replacement; spread of the statistics.

    This is the 'standard deviation' for numbers that are otherwise computed
    once on the whole table. Projects, not samples, are the unit, because
    samples inside a project are not independent.
    """
    rng = np.random.default_rng(seed)
    n_proj = table.shape[0]
    out = {"accuracy": [], "balanced_accuracy": [], "macro_f1": [], "U": []}
    for _ in range(n_boot):
        t = table[rng.integers(0, n_proj, n_proj)]
        t = t[:, t.sum(axis=0) > 0]
        m = majority_prediction_metrics(t)
        out["accuracy"].append(m["accuracy"])
        out["balanced_accuracy"].append(m["balanced_accuracy"])
        out["macro_f1"].append(m["macro_f1"])
        out["U"].append(mutual_information_bits(t) / entropy_bits(t.sum(axis=0)))
    return {k: {"sd": float(np.std(v, ddof=1)),
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for k, v in out.items()}


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def heatmap(table_df: pd.DataFrame, path: Path, title: str, max_labels: int = 70):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = table_df.to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    order = np.lexsort((-counts.sum(axis=1), share.argmax(axis=1)))
    share, counts = share[order], counts[order]
    labels = table_df.index.to_numpy()[order]
    sizes = counts.sum(axis=1)

    n = len(share)
    height = min(max(4.0, 0.16 * n + 2.0), 30.0) if n <= max_labels else 11.0
    fig, (ax, axs) = plt.subplots(1, 2, figsize=(10, height), sharey=True,
                                  gridspec_kw={"width_ratios": [5, 1.2]})
    im = ax.imshow(share, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_xticks(range(share.shape[1]))
    ax.set_xticklabels(table_df.columns, rotation=40, ha="right")
    if n <= max_labels:
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=7)
    else:
        ax.set_yticks([])
        ax.set_ylabel(f"{n} projects, grouped by majority region, largest first")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of the project's samples")

    axs.barh(range(n), sizes, color="0.55", height=0.9)
    axs.set_xscale("log")
    # Plain-number ticks. When the sizes span less than a decade, matplotlib
    # labels the minor ticks too (4x10^1, 6x10^1, ...) and they overlap.
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = sizes.min(), sizes.max()
    decades = [10 ** e for e in range(8) if lo <= 10 ** e <= hi]
    steps = [m * 10 ** e for e in range(8) for m in (1, 2, 5) if lo <= m * 10 ** e <= hi]
    ticks = decades if len(decades) >= 2 else (steps or [hi])
    while len(ticks) > 5:
        ticks = ticks[::2]
    axs.xaxis.set_major_locator(FixedLocator(ticks))
    axs.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axs.xaxis.set_minor_formatter(NullFormatter())
    axs.set_xlabel("Samples (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def null_plot(obs: dict, nulls: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, label) in zip(axes, [("U", "I(P;R)/H(R)"),
                                       ("accuracy", "Majority-region accuracy"),
                                       ("balanced_accuracy", "Balanced accuracy")]):
        null = np.asarray(nulls[key])
        mean = float(null.mean())
        # The null is usually far narrower than its distance to the observed
        # value, so a histogram on the full 0-1 axis is invisible. The full axis
        # marks the null mean; an inset zooms in on the null's shape.
        ax.axvline(mean, color="0.45", lw=3, label="Shuffled regions (mean)")
        ax.axvline(obs[key], color="C3", lw=2, label="Observed")
        ax.set_xlim(0, 1.02)
        ax.set_yticks([])
        ax.set_xlabel(label)
        ax.set_title(f"observed {obs[key]:.3f}, null mean {mean:.3f}", fontsize=9)

        # put the inset in the widest empty stretch of the axis
        marks = sorted([0.0, mean / 1.02, obs[key] / 1.02, 1.0])
        width, start = max((marks[i + 1] - marks[i], marks[i]) for i in range(3))
        w = max(min(0.42, width - 0.08), 0.25)
        ins = ax.inset_axes([start + (width - w) / 2, 0.38, w, 0.5])
        lo, hi = float(null.min()), float(null.max())
        pad = 0.15 * (hi - lo) if hi > lo else 5e-4
        ins.hist(null, bins=30, range=(lo - pad, hi + pad), color="0.6")
        decimals = max(3, int(np.ceil(-np.log10(hi - lo + 2 * pad))) + 1)
        ins.xaxis.set_major_locator(MaxNLocator(3))
        ins.xaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
        ins.tick_params(labelsize=6)
        ins.set_yticks([])
        ins.set_title("null, zoomed in", fontsize=7)
        vals, cnt = np.unique(np.round(null, 12), return_counts=True)
        if cnt.max() > len(null) / 2:   # most shuffles give one exact value
            ins.set_yscale("log")       # so the few other shuffles still show
            ins.set_title("null, zoomed in (log count)", fontsize=7)
            mode = vals[cnt.argmax()]
            left = (mode - lo + pad) / (hi - lo + 2 * pad) < 0.5
            ins.text(0.95 if left else 0.05, 0.6,
                     f"{cnt.max():,} of {len(null):,} shuffles\n= {mode:.{decimals}f}",
                     transform=ins.transAxes, ha="right" if left else "left", fontsize=6)
    axes[0].legend(loc="lower center", frameon=False, fontsize=8)
    fig.suptitle(f"Observed value against the permutation null ({len(nulls['U']):,} "
                 "shuffles of region among samples, projects fixed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main analysis
# --------------------------------------------------------------------------
def analyse(df: pd.DataFrame, out: Path, n_perm: int, n_boot: int, seed: int,
            info: dict, make_plots: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    projects, regions, p_idx, r_idx = build_indices(df)
    n_proj, n_reg = len(projects), len(regions)
    table = table_from_indices(p_idx, r_idx, n_proj, n_reg)
    N = int(table.sum())

    # Step 1: contingency table
    table_df = pd.DataFrame(table, index=projects, columns=regions)
    table_df.index.name = "project"
    table_df = table_df.loc[table_df.sum(axis=1).sort_values(ascending=False).index]
    table_df.to_csv(out / "contingency_table.csv")

    # Step 2: single-region projects
    regions_per_project = (table > 0).sum(axis=1)
    single = regions_per_project == 1
    sizes = table.sum(axis=1)
    purity = table.max(axis=1) / sizes
    proj = pd.DataFrame({
        "project": projects, "n_samples": sizes,
        "n_regions": regions_per_project,
        "majority_region": [regions[i] for i in table.argmax(axis=1)],
        "purity": purity,
    }).sort_values("n_samples", ascending=False)
    proj.to_csv(out / "project_summary.csv", index=False)

    # Step 3: majority-region prediction
    m = majority_prediction_metrics(table)
    region_counts = table.sum(axis=0)
    baseline_acc = region_counts.max() / N
    region_df = pd.DataFrame({
        "region": regions, "n_samples": region_counts,
        "n_projects": (table > 0).sum(axis=0),
        "n_projects_majority": np.bincount(table.argmax(axis=1), minlength=n_reg),
        "recall": m["per_region_recall"], "precision": m["per_region_precision"],
        "f1": m["per_region_f1"],
    })
    region_df.to_csv(out / "region_summary.csv", index=False)

    # Step 4: uncertainty coefficient + permutation test
    h_r = entropy_bits(region_counts)
    mi = mutual_information_bits(table)
    U = mi / h_r if h_r > 0 else float("nan")
    u_null, acc_null, bal_null = permutation_test(p_idx, r_idx, n_proj, n_reg,
                                                  n_perm, seed)

    def pval(null, obs):  # one-sided, with the +1 correction
        return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))

    boot = project_bootstrap(table, n_boot, seed + 1) if n_boot > 0 else {}

    res = {
        "input": info,
        "n_samples": N, "n_projects": n_proj, "n_regions": n_reg,
        "regions": regions,
        "step2_single_region": {
            "projects_single_region": int(single.sum()),
            "pct_projects_single_region": float(100 * single.mean()),
            "samples_in_single_region_projects": int(sizes[single].sum()),
            "pct_samples_in_single_region_projects": float(100 * sizes[single].sum() / N),
            "projects_with_one_sample": int((sizes == 1).sum()),
            "pct_projects_single_region_among_projects_with_2plus_samples":
                float(100 * single[sizes >= 2].mean()) if (sizes >= 2).any() else None,
            "median_purity": float(np.median(purity)),
        },
        "step3_majority_region_prediction": {
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "weighted_f1": m["weighted_f1"],
            "macro_f1": m["macro_f1"],
            "baseline_majority_class_accuracy": float(baseline_acc),
            "baseline_majority_class_region": regions[int(region_counts.argmax())],
            "baseline_chance_balanced_accuracy": float(1 / n_reg),
            "bootstrap_over_projects": {k: boot[k] for k in
                                        ("accuracy", "balanced_accuracy", "macro_f1")
                                        } if boot else None,
        },
        "step4_uncertainty_coefficient": {
            "H_R_bits": h_r, "I_PR_bits": mi, "U_R_given_P": U,
            "bootstrap_over_projects": boot.get("U") if boot else None,
            "permutation": {
                "n_permutations": n_perm, "seed": seed,
                "U_null_mean": float(u_null.mean()),
                "U_null_max": float(u_null.max()),
                "U_minus_null_mean": float(U - u_null.mean()),
                "p_value_U": pval(u_null, U),
                "accuracy_null_mean": float(acc_null.mean()),
                "p_value_accuracy": pval(acc_null, m["accuracy"]),
                "balanced_accuracy_null_mean": float(bal_null.mean()),
                "p_value_balanced_accuracy": pval(bal_null, m["balanced_accuracy"]),
            },
        },
    }
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    (out / "summary.md").write_text(render_md(res, region_df))

    if make_plots:
        heatmap(table_df, out / "heatmap_all_projects.png",
                "Geographic composition of each project")
        mixed = table_df[(table_df > 0).sum(axis=1) > 1]
        if len(mixed):
            heatmap(mixed, out / "heatmap_mixed_projects.png",
                    f"Projects with samples from more than one region ({len(mixed)})")
        null_plot({"U": U, "accuracy": m["accuracy"],
                   "balanced_accuracy": m["balanced_accuracy"]},
                  {"U": u_null, "accuracy": acc_null, "balanced_accuracy": bal_null},
                  out / "permutation_null.png")
    return res


def render_md(r: dict, region_df: pd.DataFrame) -> str:
    s2, s3 = r["step2_single_region"], r["step3_majority_region_prediction"]
    s4 = r["step4_uncertainty_coefficient"]
    p = s4["permutation"]
    b3 = s3["bootstrap_over_projects"] or {}
    b4 = s4["bootstrap_over_projects"] or {}

    def sd(d, k):
        return f" (SD {d[k]['sd']:.3f} over projects)" if d and k in d else ""

    # Is the null above the plain baselines (small projects fit their own
    # majority) or equal to them (shuffled projects all follow the largest region)?
    null_vs_base = max(p["accuracy_null_mean"] - s3["baseline_majority_class_accuracy"],
                       p["balanced_accuracy_null_mean"] - s3["baseline_chance_balanced_accuracy"])
    if null_vs_base < 0.005:
        null_reason = (
            "the same as the majority-class baseline and chance: the projects are large "
            "enough that a shuffled project's majority is almost always "
            f"{s3['baseline_majority_class_region']}, so without a real association the "
            "project labels add nothing to the plain baselines.")
    else:
        null_reason = (
            f"above the majority-class baseline ({s3['baseline_majority_class_accuracy']:.3f}) "
            f"and chance ({s3['baseline_chance_balanced_accuracy']:.3f}), because small projects "
            "fit their own majority by construction; compare the observed values with these "
            "null means, not with the plain baselines.")

    lines = [
        "# Project x region analysis",
        "",
        f"Data: {r['n_samples']:,} samples, {r['n_projects']:,} projects, "
        f"{r['n_regions']} regions (file `{Path(r['input']['input_file']).name}`, "
        f"columns `{r['input']['project_column']}` and `{r['input']['region_column']}`).",
        "",
        "## 2. Projects from a single region",
        f"- {s2['projects_single_region']:,} of {r['n_projects']:,} projects "
        f"({s2['pct_projects_single_region']:.1f}%) have samples from one region only.",
        f"- They hold {s2['pct_samples_in_single_region_projects']:.1f}% of the samples.",
        f"- Median project purity (share of the majority region): {s2['median_purity']:.3f}.",
    ]
    if s2["projects_with_one_sample"]:
        lines.append(
            f"- {s2['projects_with_one_sample']} projects have a single sample and are "
            f"single-region trivially; among projects with 2+ samples the share is "
            f"{s2['pct_projects_single_region_among_projects_with_2plus_samples']:.1f}%.")
    lines += [
        "",
        "## 3. Predicting region from the project's majority region",
        f"- Accuracy: {s3['accuracy']:.3f}{sd(b3, 'accuracy')}. "
        f"Majority-class baseline ({s3['baseline_majority_class_region']}): "
        f"{s3['baseline_majority_class_accuracy']:.3f}.",
        f"- Balanced accuracy: {s3['balanced_accuracy']:.3f}{sd(b3, 'balanced_accuracy')}. "
        f"Chance: {s3['baseline_chance_balanced_accuracy']:.3f}.",
        f"- Macro F1: {s3['macro_f1']:.3f}{sd(b3, 'macro_f1')}; weighted F1: {s3['weighted_f1']:.3f}.",
        "- This measures association inside the existing projects, not "
        "generalisation to unseen projects.",
        "",
        "## 4. Uncertainty coefficient I(P;R)/H(R)",
        f"- H(R) = {s4['H_R_bits']:.3f} bits, I(P;R) = {s4['I_PR_bits']:.3f} bits, "
        f"U = {s4['U_R_given_P']:.3f}{sd(b4 and {'U': b4}, 'U')}.",
        f"- Permutation test ({p['n_permutations']:,} shuffles of region among samples, "
        f"projects fixed): null mean U = {p['U_null_mean']:.4f}, max {p['U_null_max']:.4f}; "
        f"p = {p['p_value_U']:.2g} (smallest possible: {1/(1+p['n_permutations']):.1g}).",
        f"- Under the same null, majority-region accuracy averages {p['accuracy_null_mean']:.3f} "
        f"and balanced accuracy {p['balanced_accuracy_null_mean']:.3f}, {null_reason}",
        "",
        "## Per region",
        "",
        "| Region | Samples | Projects | Projects where it is the majority | Recall | Precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in region_df.iterrows():
        lines.append(f"| {row.region} | {row.n_samples:,} | {row.n_projects} | "
                     f"{row.n_projects_majority} | {row.recall:.3f} | {row.precision:.3f} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def self_test() -> None:
    """Small checks with answers worked out by hand."""
    # Gail's hypothetical example: P1..P3, P5 pure, P4 mixed 150/100.
    df = pd.DataFrame({
        "project": ["P1"] * 500 + ["P2"] * 300 + ["P3"] * 200
                   + ["P4"] * 250 + ["P5"] * 400,
        "region": ["EuNA"] * 500 + ["EAsia"] * 300 + ["SSA"] * 200
                  + ["EuNA"] * 150 + ["EAsia"] * 100 + ["Other"] * 400,
    })
    projects, regions, p_idx, r_idx = build_indices(df)
    t = table_from_indices(p_idx, r_idx, len(projects), len(regions))
    m = majority_prediction_metrics(t)
    assert abs(m["accuracy"] - (1650 - 100) / 1650) < 1e-12, m["accuracy"]
    # EAsia recall = 300/400, others 1.0
    assert abs(m["balanced_accuracy"] - (3 + 0.75) / 4) < 1e-12
    # perfectly confounded table -> U = 1, accuracy = 1
    pure = np.diag([10, 20, 30])
    assert abs(mutual_information_bits(pure) / entropy_bits(pure.sum(0)) - 1) < 1e-12
    assert majority_prediction_metrics(pure)["accuracy"] == 1.0
    # independent table -> U = 0
    ind = np.outer([10, 20, 30], [1, 2, 3])
    assert abs(mutual_information_bits(ind)) < 1e-12
    print("Self-test passed: hand-worked examples give the expected values.")
    print(f"  Gail's example: accuracy {m['accuracy']:.4f}, "
          f"balanced accuracy {m['balanced_accuracy']:.4f}, "
          f"U {mutual_information_bits(t)/entropy_bits(t.sum(0)):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata", nargs="?", help="sample metadata table")
    ap.add_argument("--out", default="project_region_results")
    ap.add_argument("--project-col")
    ap.add_argument("--region-col")
    ap.add_argument("--sample-col")
    ap.add_argument("--samples", help="file of sample ids to keep, one per line")
    ap.add_argument("--min-project-size", type=int, default=1,
                    help="drop projects with fewer samples (default 1: keep all)")
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="project-level bootstrap replicates for SD (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return
    if not args.metadata:
        ap.error("give a metadata file, or --self-test")

    df, info = load(args)
    if df.empty:
        sys.exit("No samples left after removing missing project/region.")
    res = analyse(df, Path(args.out), args.permutations, args.bootstrap,
                  args.seed, info)
    print((Path(args.out) / "summary.md").read_text())
    print(f"Files written to {Path(args.out).resolve()}")
    return res


if __name__ == "__main__":
    main()
