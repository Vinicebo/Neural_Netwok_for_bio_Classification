"""Sensitivity: rerun the body-site benchmark without the 6 low-quality studies.

The 22/09 meeting raised that studies with >40% unassigned reads (or zero Firmicutes) may be
low-quality and distort the extremes. The list comes from outputs/low_quality_studies.csv
(experiments/low_quality_studies.py) -- never hard-coded here. Together they hold 699 of the
47,382 modelled samples.

Conditions (same seed and config.yaml hyperparameters; validation reused from validate.py
through ablation_unassigned.run_condition):
  a_all                       every study, every feature (= the published numbers)
  a_prime_test_good_only      LOPO only: the low-quality samples stay in TRAINING but are never
                              scored. Each of them gets its own group id, and validate.lopo
                              only holds out groups with >= min_test_samples samples.
  b_no_lowq                   the 6 studies removed from training and test
  b_no_lowq_minus_unassigned  the same, also without the ';__' columns (ablation condition B)
  ref_all_minus_unassigned    every study without the ';__' columns, read from the existing
                              ablation output (outputs_ablation*/), not recomputed

Why a_prime: removing the studies changes BOTH the training set and the test set. a_prime
shares b's test set (the same 86 held-out studies) but trains on everything, so
    a_prime - a_all  = effect of not scoring the low-quality studies
    b - a_prime      = effect of not training on them (the question the professor asked)

At genus, a_all is read from outputs_genus/metrics.json (identical data, seed and config;
the genus table was verified against Zenodo's MD5) unless --recompute-baseline is passed.

Long genus runs are checkpointed to <out-dir>/checkpoint_<rank>.jsonl and resume.

Run from bodysite_xproject/:
    python experiments/exclude_low_quality.py --config config.yaml --rank phylum
    python experiments/exclude_low_quality.py --config config.yaml --rank genus
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design, lopo  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition, unassigned_columns)
from site_scheme_test import per_class_f1  # noqa: E402

MIN_ROWS = {"genus": 50000}   # guard: a truncated cache once held 33 genus samples
SUMMARY_COLS = ["rank", "condition", "n_studies", "n_samples", "n_features",
                "n_held_out_projects", "lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap",
                "study_control_acc", "source"]


def rank_config(base, rank):
    cfg = copy.deepcopy(base)
    cfg["prime"] = {**base.get("prime", {}), "rank": rank}
    cfg["feature_level"] = rank
    return cfg


def signature(meta, n_features, drop):
    digest = hashlib.sha1("\n".join(sorted(drop)).encode("utf-8")).hexdigest()[:12]
    return f"{len(meta)}|{meta.project.nunique()}|{n_features}|{digest}"


def summary_row(rank, condition, meta, n_features, source, lo=None, mixed=None, ctrl=None,
                row=None):
    """One summary line, either from a run_condition row or from raw validate outputs."""
    if row is not None:
        lo_b, lo_f1, n_held = row["lopo_balacc"], row["lopo_macro_f1"], row["n_held_out_projects"]
        mixed, ctrl = row["mixed_baseline"], row["study_control_acc"]
    else:
        lo_b, lo_f1 = round(lo["pooled_balanced_accuracy"], 4), round(lo["pooled_macro_f1"], 4)
        n_held = lo["n_held_out_projects"]
    gap = round(mixed - lo_b, 4) if mixed is not None and not np.isnan(mixed) else np.nan
    return {"rank": rank, "condition": condition, "n_studies": int(meta.project.nunique()),
            "n_samples": int(len(meta)), "n_features": int(n_features),
            "n_held_out_projects": int(n_held), "lopo_balacc": lo_b, "lopo_macro_f1": lo_f1,
            "mixed_baseline": mixed if mixed is not None else np.nan, "gap": gap,
            "study_control_acc": ctrl if ctrl is not None else np.nan, "source": source}


def merge_csv(path, new, rank):
    """Replace this rank's rows, keep the other rank's."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["rank"] != rank], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--rank", default="phylum", choices=["phylum", "order", "genus"])
    ap.add_argument("--out-dir", default="./outputs_lowq")
    ap.add_argument("--recompute-baseline", action="store_true",
                    help="recompute a_all at genus instead of reading outputs_genus/metrics.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    base = yaml.safe_load(open(args.config))
    config = rank_config(base, args.rank)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / f"checkpoint_{args.rank}.jsonl"
    done = load_checkpoint(ckpt_path)

    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS.get(args.rank, 0):
        raise SystemExit(f"[lowq] only {len(X)} samples loaded at {args.rank} -- the cache file "
                         "looks truncated; refusing to run")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    lowq = pd.read_csv(Path(base["out_dir"]) / "low_quality_studies.csv")
    lowq_ids = sorted(lowq["project"])
    is_lowq = meta.project.isin(lowq_ids).values
    print(f"[lowq] {args.rank}: {len(meta)} samples / {meta.project.nunique()} studies; "
          f"low-quality: {len(lowq_ids)} studies, {int(is_lowq.sum())} samples "
          f"({', '.join(lowq['name'])})")
    unassigned = unassigned_columns(X.columns)

    # --- design after the exclusion: does any body site fall below min_projects_per_site? ---
    meta_b_all = meta[~is_lowq].reset_index(drop=True)
    X_b_all = X[~is_lowq].reset_index(drop=True)
    per_site_before = meta.groupby("site_std").project.nunique()
    n_proj_b, eligible_b = audit_design(meta_b_all, config["min_projects_per_site"])
    dropped_sites = sorted(set(eligible) - set(eligible_b))
    if dropped_sites:
        print(f"[lowq] WARNING: body sites below min_projects_per_site after exclusion: "
              f"{dropped_sites} -- they are removed from the b conditions")
    mb = meta_b_all.site_std.isin(eligible_b).values
    X_b, meta_b = X_b_all[mb].reset_index(drop=True), meta_b_all[mb].reset_index(drop=True)
    design = {"rank": args.rank, "low_quality_projects": lowq_ids,
              "n_low_quality_samples": int(is_lowq.sum()),
              "projects_per_site_before": per_site_before.to_dict(),
              "projects_per_site_after": meta_b.groupby("site_std").project.nunique().to_dict(),
              "sites_dropped": dropped_sites}
    (out / f"design_{args.rank}.json").write_text(json.dumps(design, indent=2))

    keep_awake(True)
    rows, f1_rows = [], []

    def record(cond, summ, labels, cm):
        rows.append(summ)
        for c, f in per_class_f1(cm, labels).items():
            f1_rows.append({"rank": args.rank, "condition": cond, "body_site": c, "f1": f})

    def cached(cond, sig):
        rec = done.get(f"{args.rank}|{cond}")
        if rec and rec.get("signature") == sig:
            print(f"[lowq] {cond}: from checkpoint")
            record(cond, rec["summary"], rec["labels"], rec["confusion_matrix"])
            return True
        return False

    def save(cond, sig, summ, lo):
        append_checkpoint(ckpt_path, {"key": f"{args.rank}|{cond}", "signature": sig,
                                      "summary": summ, "labels": lo["labels"],
                                      "confusion_matrix": lo["confusion_matrix"]})
        record(cond, summ, lo["labels"], lo["confusion_matrix"])

    try:
        # a_all
        cond, sig = "a_all", signature(meta, X.shape[1], [])
        if not cached(cond, sig):
            metrics_path = Path(f"outputs_{args.rank}/metrics.json") if args.rank != "phylum" \
                else Path(base["out_dir"]) / "metrics.json"
            if args.rank == "genus" and not args.recompute_baseline and metrics_path.exists():
                mj = json.loads(metrics_path.read_text())
                if mj["n_samples"] != len(meta):
                    raise SystemExit(f"[lowq] {metrics_path} has {mj['n_samples']} samples, "
                                     f"expected {len(meta)}; pass --recompute-baseline")
                lo = mj["lopo_honest"]
                summ = summary_row(args.rank, cond, meta, X.shape[1], str(metrics_path), lo=lo,
                                   mixed=round(mj["mixed_kfold_baseline"]["balanced_accuracy"], 4),
                                   ctrl=round(mj["project_fingerprint_control"]["accuracy"], 4))
                print(f"[lowq] a_all read from {metrics_path}")
                save(cond, sig, summ, lo)
            else:
                row, lo = run_condition(X, meta, config, cond, [], "none")
                save(cond, sig, summary_row(args.rank, cond, meta, X.shape[1], "computed",
                                            row=row), lo)

        # a_prime: train on everything, score only the good studies (LOPO only)
        cond = "a_prime_test_good_only"
        sig = signature(meta, X.shape[1], ["a_prime"] + lowq_ids)
        if not cached(cond, sig):
            groups = meta.project.astype(str).values.copy()
            groups[is_lowq] = [f"lowq_singleton_{i}" for i in range(int(is_lowq.sum()))]
            t0 = time.time()
            lo = lopo(X, meta.site_std.values, groups, config)
            print(f"  [{cond}] LOPO={lo['pooled_balanced_accuracy']:.3f} "
                  f"held-out={lo['n_held_out_projects']} ({time.time() - t0:.0f}s)")
            save(cond, sig, summary_row(args.rank, cond, meta, X.shape[1],
                                        "computed (LOPO only)", lo=lo), lo)

        # b conditions
        for cond, drop in [("b_no_lowq", []), ("b_no_lowq_minus_unassigned", unassigned)]:
            sig = signature(meta_b, X_b.shape[1] - len(drop), drop)
            if not cached(cond, sig):
                row, lo = run_condition(X_b, meta_b, config, cond, drop, "none")
                save(cond, sig, summary_row(args.rank, cond, meta_b, X_b.shape[1] - len(drop),
                                            "computed", row=row), lo)
    finally:
        keep_awake(False)

    # reference: every study without ';__' (ablation condition B, existing output)
    abl_dir = Path("outputs_ablation") if args.rank == "phylum" else Path(f"outputs_ablation_{args.rank}")
    if (abl_dir / "ablation_summary.csv").exists():
        s = pd.read_csv(abl_dir / "ablation_summary.csv")
        r = s[(s.condition == "B_minus_unassigned") & (s.normalization == "none")].iloc[0]
        det = json.loads((abl_dir / "ablation_results.json").read_text())["detail"][
            "B_minus_unassigned|none"]
        summ = {"rank": args.rank, "condition": "ref_all_minus_unassigned",
                "n_studies": int(meta.project.nunique()), "n_samples": int(len(meta)),
                "n_features": int(r.n_features), "n_held_out_projects": int(r.n_held_out_projects),
                "lopo_balacc": r.lopo_balacc, "lopo_macro_f1": r.lopo_macro_f1,
                "mixed_baseline": r.mixed_baseline, "gap": r.gap,
                "study_control_acc": r.study_control_acc,
                "source": str(abl_dir / "ablation_summary.csv")}
        record("ref_all_minus_unassigned", summ, det["labels"], det["confusion_matrix"])

    summary = merge_csv(out / "summary.csv", pd.DataFrame(rows)[SUMMARY_COLS], args.rank)
    per_class = merge_csv(out / "per_class_f1.csv", pd.DataFrame(f1_rows), args.rank)

    pd.set_option("display.width", 220)
    print("\n=== summary ===")
    print(summary[summary["rank"] == args.rank].drop(columns="source").to_string(index=False))
    print("\n=== per-class F1 ===")
    pc = per_class[per_class["rank"] == args.rank].pivot(index="body_site", columns="condition",
                                                         values="f1")
    print(pc.round(3).to_string())
    if dropped_sites:
        print(f"\nNOTE: body sites removed after the exclusion: {dropped_sites}")


if __name__ == "__main__":
    main()
