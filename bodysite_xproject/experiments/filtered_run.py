"""Full pipeline run with the unassigned/unclassified bins removed.

`main.py` has no feature-drop switch (by design -- the main pipeline keeps every
feature until the professor decides otherwise), so this reproduces its complete
output set for the filtered condition by reusing main.py's own helpers. Nothing in
the main pipeline is modified.

Produces, in --out-dir: metrics.json, lopo_per_project.csv, project_by_site.csv,
depth_by_project.csv, lopo_confusion.png -- the same artifacts main.py writes.

Run from bodysite_xproject/:
    python experiments/filtered_run.py --config <cfg> --out-dir ./outputs_genus_filtered
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation_unassigned import unassigned_columns  # noqa: E402
from data import load_dataset  # noqa: E402
from main import depth_by_project_report, plot_confusion  # noqa: E402
from validate import audit_design, lopo, mixed_cv_baseline, project_control  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, meta = load_dataset(config)
    n_proj_per_site, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    drop = unassigned_columns(X.columns)
    total = X.to_numpy().sum()
    dropped_fraction = float(X[drop].to_numpy().sum() / total) if drop else 0.0
    keep = [c for c in X.columns if c not in set(drop)]
    X = X[keep]
    print(f"[filtered] dropped {len(drop)} unassigned columns "
          f"({dropped_fraction:.2%} of all counts) -> {len(keep)} features")
    print(f"[filtered] modeling {len(meta)} samples across {len(eligible)} body sites")

    y, groups = meta.site_std.values, meta.project.values
    depth_summary = depth_by_project_report(X, meta, out / "depth_by_project.csv")

    print("[filtered] running leave-one-project-out ...")
    lo = lopo(X, y, groups, config)
    print("[filtered] running mixed k-fold baseline ...")
    mixed = mixed_cv_baseline(X, y, config)
    print("[filtered] running project-fingerprint control ...")
    ctrl = project_control(X, groups, config)

    elapsed = time.time() - t0
    results = {
        "source": config.get("source"),
        "rank": config.get("prime", {}).get("rank", config.get("feature_level")),
        "normalization": config.get("normalization", "none"),
        "filter": "unassigned/unclassified removed",
        "n_features": len(keep),
        "n_dropped_features": len(drop),
        "dropped_columns": drop,
        "dropped_count_fraction": dropped_fraction,
        "elapsed_seconds": round(elapsed, 1),
        "eligible_sites": eligible,
        "n_samples": int(len(y)),
        "projects_per_site": n_proj_per_site.to_dict(),
        "depth_by_project_summary": depth_summary,
        "lopo_honest": {k: v for k, v in lo.items() if k != "per_project"},
        "mixed_kfold_baseline": mixed,
        "project_fingerprint_control": ctrl,
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    pd.DataFrame(lo["per_project"]).to_csv(out / "lopo_per_project.csv", index=False)
    pd.crosstab(meta.site_std, meta.project).to_csv(out / "project_by_site.csv")
    plot_confusion(lo["confusion_matrix"], lo["labels"], out / "lopo_confusion.png")

    chance = 1.0 / len(lo["labels"])
    print("\n===== SUMMARY (filtered) =====")
    print(f"LOPO: balanced_acc={lo['pooled_balanced_accuracy']:.4f} "
          f"({lo['pooled_balanced_accuracy'] / chance:.3f}x chance)  "
          f"macro_f1={lo['pooled_macro_f1']:.4f}  folds={lo['n_held_out_projects']}")
    print(f"Mixed baseline: {mixed['balanced_accuracy']:.4f}  "
          f"gap={mixed['balanced_accuracy'] - lo['pooled_balanced_accuracy']:.4f}")
    print(f"Study control: {ctrl}")
    print(f"Elapsed: {elapsed:.0f}s")
    print(f"[save] {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
