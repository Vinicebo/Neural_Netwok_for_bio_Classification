"""Grouped (family-level) permutation importance at genus (round 4, Task 4).

At genus only 120 of 4,593 genera have a positive permutation importance for body site; the
rest are zero or slightly negative (noise). With thousands of correlated genera, shuffling
ONE genus barely hurts because others carry the same signal, so a zero can mean
"redundant" as well as "irrelevant". Shuffling a whole family at once -- the same row
permutation applied to every column of the block -- removes the shared signal too:

  block importance >> sum of the members' individual importances  -> redundancy
  block importance ~ 0                                              -> irrelevant (within
                                                                       what the family holds)

It can still underestimate when OTHER families carry the same information.

The two models are rebuilt exactly as experiments/study_feature_importance.py built them
(same samples, train_test_split(25%, stratified, seed), forest, capped holdout), so the
individual importances already in outputs_genus/*_feature_importance.csv refer to the same
model. Sanity check: a few genera are also run as one-column "groups" and compared with
those stored values (they should agree within permutation noise). Scoring is accuracy, the
same default scorer the individual importances used.

Order: the named families of fig8 (and a "Prevotella clades" group) first, then every
family with >= --min-genera genera, checkpointed so a stop keeps what is done.

Writes outputs_genus/grouped_importance.csv and outputs_genus/grouped_importance_fit.json.

Run from bodysite_xproject/:
    python experiments/grouped_importance.py --config config.yaml
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from exclude_low_quality import MIN_ROWS, rank_config  # noqa: E402
from study_feature_importance import MIN_SAMPLES_PER_STUDY  # noqa: E402

NAMED_FAMILIES = ["f__Prevotellaceae", "f__Lachnospiraceae", "f__Tannerellaceae",
                  "f__Campylobacteraceae", "f__Fusobacteriaceae"]
CHECK_GENERA = ["g__Prevotella", "g__Prevotella_9", "g__Prevotella_7", "g__Alloprevotella",
                "g__Campylobacter", "g__Parabacteroides", "g__Anaerostipes",
                "g__Fusobacterium", "g__Fusicatenibacter", "g__Blautia", "g__Coprococcus"]


def field(col, i):
    parts = col.split(";")
    return parts[i] if len(parts) > i else ""


def build_groups(columns, min_genera):
    fam = pd.Series([field(c, 4) for c in columns], index=columns)
    named_fam = fam[fam.str.startswith("f__") & (fam.str.len() > 3)]
    by_family = {f: list(cols) for f, cols in named_fam.groupby(named_fam).groups.items()}
    groups = []   # (kind, name, columns)
    for f in NAMED_FAMILIES:
        groups.append(("named family", f, by_family.get(f, [])))
    prevotella = [c for c in columns if field(c, 5).startswith("g__Prevotella")]
    groups.append(("custom", "g__Prevotella* (all numbered clades)", prevotella))
    for g in CHECK_GENERA:
        hit = [c for c in columns if c.endswith(";" + g)]
        groups.append(("single-genus check", g, hit))
    for f, cols in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        if len(cols) >= min_genera and f not in NAMED_FAMILIES:
            groups.append(("family", f, cols))
    return groups


def fit_like_importance_for(X, y, config, max_perm_holdout, label):
    """Same split, forest and holdout cap as study_feature_importance.importance_for."""
    rf_params = dict(config["rf"])
    rf_params.setdefault("random_state", config.get("random_state", 42))
    strat = y if pd.Series(y).value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.values, y, test_size=0.25, random_state=config.get("random_state", 42), stratify=strat)
    t0 = time.time()
    clf = RandomForestClassifier(**rf_params).fit(X_tr, y_tr)
    report = {"n_train": int(len(y_tr)), "n_holdout": int(len(y_te)),
              "holdout_accuracy": float(clf.score(X_te, y_te)), "fit_seconds": round(time.time() - t0)}
    X_perm, y_perm = X_te, y_te
    if len(y_te) > max_perm_holdout:
        strat_te = y_te if pd.Series(y_te).value_counts().min() >= 2 else None
        X_perm, _, y_perm, _ = train_test_split(
            X_te, y_te, train_size=max_perm_holdout,
            random_state=config.get("random_state", 42), stratify=strat_te)
    report["n_permutation_holdout"] = int(len(y_perm))
    report["baseline_accuracy_on_permutation_holdout"] = float(clf.score(X_perm, y_perm))
    print(f"[{label}] fit {report['fit_seconds']}s, holdout acc {report['holdout_accuracy']:.3f}, "
          f"permutation holdout {len(y_perm)} rows")
    return clf, np.array(X_perm), np.asarray(y_perm), report


def block_importance(clf, X_perm, y_perm, col_idx, baseline, n_repeats, name, seed):
    """Drop in accuracy when the block's columns are shuffled together (one row permutation
    shared by every column of the block). Modifies X_perm in place and restores it."""
    rng = np.random.default_rng([seed, int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)])
    orig = X_perm[:, col_idx].copy()
    drops = []
    try:
        for _ in range(n_repeats):
            X_perm[:, col_idx] = orig[rng.permutation(len(y_perm))]
            drops.append(baseline - clf.score(X_perm, y_perm))
    finally:
        X_perm[:, col_idx] = orig
    return float(np.mean(drops)), float(np.std(drops))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--max-perm-holdout", type=int, default=3000,
                    help="must match the genus run of study_feature_importance.py (3000)")
    ap.add_argument("--min-genera", type=int, default=3)
    ap.add_argument("--only-named", action="store_true",
                    help="stop after the named families, the Prevotella group and the checks")
    ap.add_argument("--out-dir", default="./outputs_genus")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    base = yaml.safe_load(open(args.config))
    config = rank_config(base, "genus")
    out = Path(args.out_dir)
    ckpt_path = out / "grouped_importance_checkpoint.jsonl"
    done = load_checkpoint(ckpt_path)

    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS["genus"]:
        raise SystemExit(f"[grouped] only {len(X)} genus samples -- cache looks truncated")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    col_pos = {c: i for i, c in enumerate(X.columns)}

    groups = build_groups(list(X.columns), args.min_genera)
    n_named = sum(1 for k, _, _ in groups if k != "family")
    print(f"[grouped] {len(groups)} groups: {n_named} named/custom/check + "
          f"{len(groups) - n_named} families with >= {args.min_genera} genera")

    indiv = {lab: pd.read_csv(out / f"{lab}_feature_importance.csv")
             .set_index("taxon")["permutation_importance_mean"]
             for lab in ("study", "bodysite")}

    counts = meta.project.value_counts()
    big = counts[counts >= MIN_SAMPLES_PER_STUDY].index
    sm = meta.project.isin(big).values
    models = {"study": (X[sm].reset_index(drop=True), meta.project[sm].values),
              "bodysite": (X, meta.site_std.values)}

    fit_reports, rows = {}, []
    seed = config.get("random_state", 42)
    keep_awake(True)
    try:
        for label, (Xm, ym) in models.items():
            clf, X_perm, y_perm, rep = fit_like_importance_for(Xm, ym, config,
                                                               args.max_perm_holdout, label)
            fit_reports[label] = rep
            baseline = rep["baseline_accuracy_on_permutation_holdout"]
            t0 = time.time()
            for i, (kind, name, cols) in enumerate(groups):
                if args.only_named and kind == "family":
                    break
                key = f"{label}|{name}"
                if key in done and done[key]["n_columns"] == len(cols):
                    rows.append(done[key])
                    continue
                if not cols:
                    rec = {"key": key, "model": label, "kind": kind, "group": name,
                           "n_columns": 0, "grouped_imp_mean": np.nan, "grouped_imp_std": np.nan}
                else:
                    mean, sd = block_importance(clf, X_perm, y_perm,
                                                [col_pos[c] for c in cols], baseline,
                                                args.n_repeats, name, seed)
                    ind = indiv[label].reindex(cols)
                    rec = {"key": key, "model": label, "kind": kind, "group": name,
                           "n_columns": len(cols), "grouped_imp_mean": round(mean, 6),
                           "grouped_imp_std": round(sd, 6),
                           "sum_individual_imp": round(float(ind.sum()), 6),
                           "max_individual_imp": round(float(ind.max()), 6),
                           "n_individual_positive": int((ind > 1e-12).sum())}
                append_checkpoint(ckpt_path, rec)
                rows.append(rec)
                if kind != "family" or i % 25 == 0:
                    print(f"  [{label}] {i + 1}/{len(groups)} {name[:50]:50s} cols={len(cols):3d} "
                          f"block={rec['grouped_imp_mean']:.5f} sum_indiv="
                          f"{rec.get('sum_individual_imp', float('nan')):.5f} "
                          f"({time.time() - t0:.0f}s)")
            del clf
    finally:
        keep_awake(False)

    res = pd.DataFrame(rows).drop(columns="key")
    res["block_minus_sum_individual"] = (res.grouped_imp_mean - res.sum_individual_imp).round(6)
    res.to_csv(out / "grouped_importance.csv", index=False)
    (out / "grouped_importance_fit.json").write_text(json.dumps(
        {"n_repeats": args.n_repeats, "max_perm_holdout": args.max_perm_holdout,
         "scoring": "accuracy (estimator default, as in the individual importances)",
         "models": fit_reports}, indent=2))

    pd.set_option("display.width", 220)
    show = ["model", "group", "n_columns", "grouped_imp_mean", "grouped_imp_std",
            "sum_individual_imp", "n_individual_positive"]
    print("\n=== named families / custom ===")
    print(res[res.kind.isin(["named family", "custom"])][show].to_string(index=False))
    chk = res[res.kind == "single-genus check"].copy()
    chk["stored_individual"] = chk.apply(
        lambda r: indiv[r.model].get(next((c for c in X.columns if c.endswith(";" + r.group)),
                                          ""), np.nan), axis=1)
    print("\n=== sanity check: one-column groups vs stored individual importance ===")
    print(chk[["model", "group", "grouped_imp_mean", "grouped_imp_std", "stored_individual"]]
          .to_string(index=False))
    fam = res[res.kind == "family"]
    if len(fam):
        for lab in ("bodysite", "study"):
            f = fam[fam.model == lab].sort_values("grouped_imp_mean", ascending=False)
            print(f"\n=== top 10 families for {lab} (block importance) ===")
            print(f.head(10)[show].to_string(index=False))


if __name__ == "__main__":
    main()
