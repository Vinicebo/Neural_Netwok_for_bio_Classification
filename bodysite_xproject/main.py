"""Entry point: build the dataset, audit the crossed design, and validate the body-site
classifier with leave-one-project-out (the honest cross-project metric), plus baselines.

    python main.py --config config.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_dataset
from validate import audit_design, lopo, mixed_cv_baseline, project_control


def depth_by_project_report(X, meta, out_csv):
    """Sequencing depth (row-sum) distribution grouped by project/study.
    Large variation across studies is a possible technical shortcut for a
    cross-project classifier (it could learn depth instead of biology)."""
    depth = X.sum(axis=1)
    df = pd.DataFrame({"project": meta.project.values, "depth": depth.values})
    summary = df.groupby("project")["depth"].agg(["count", "mean", "median", "std", "min", "max"])
    summary = summary.sort_values("mean")
    summary.to_csv(out_csv)
    cv = float(summary["mean"].std() / summary["mean"].mean())
    print(f"[main] depth-by-project: {len(summary)} projects, mean depth "
          f"range [{summary['mean'].min():.0f}, {summary['mean'].max():.0f}], "
          f"CV of per-project means = {cv:.3f} (saved {out_csv})")
    if cv > 0.5:
        print("[main] WARNING: large variation in mean sequencing depth across "
              "projects -- the LOPO/project-fingerprint classifiers could be partly "
              "picking up depth as a technical shortcut rather than biology; "
              "interpret results with this in mind.")
    return {"n_projects": int(len(summary)), "cv_of_project_means": cv,
            "min_project_mean_depth": float(summary["mean"].min()),
            "max_project_mean_depth": float(summary["mean"].max())}


def plot_confusion(cm, labels, out_png):
    cm = np.array(cm, dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("LOPO confusion matrix (row-normalized)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
    print(f"[plot] saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, meta = load_dataset(config)
    removed = meta.attrs.get("removed_unassigned", [])  # studies the optional filter dropped

    # 1) audit the crossed design; keep only eligible body sites
    n_proj_per_site, eligible = audit_design(meta, config["min_projects_per_site"])
    mask = meta.site_std.isin(eligible).values
    X, meta = X[mask].reset_index(drop=True), meta[mask].reset_index(drop=True)
    y, groups = meta.site_std.values, meta.project.values
    print(f"[main] modeling {len(y)} samples across {len(eligible)} body sites")

    depth_summary = depth_by_project_report(X, meta, out / "depth_by_project.csv")

    # 2) honest metric: leave-one-project-out
    print("[main] running leave-one-project-out ...")
    lopo_res = lopo(X, y, groups, config)

    # 3) baselines / control
    print("[main] running mixed k-fold baseline ...")
    mixed = mixed_cv_baseline(X, y, config)
    print("[main] running project-fingerprint control ...")
    ctrl = project_control(X, groups, config)

    elapsed = time.time() - t0
    results = {
        "source": config.get("source", "existing_phylum"),
        "normalization": config.get("normalization", "none"),
        "max_unassigned_fraction": config.get("max_unassigned_fraction"),
        "unassigned_definition": (config.get("unassigned_definition", "no_phylum")
                                  if config.get("max_unassigned_fraction") is not None else None),
        "removed_unassigned_studies": removed,
        "n_studies": int(meta.project.nunique()),
        "elapsed_seconds": round(elapsed, 1),
        "eligible_sites": eligible,
        "n_samples": int(len(y)),
        "projects_per_site": n_proj_per_site.to_dict(),
        "depth_by_project_summary": depth_summary,
        "lopo_honest": {k: v for k, v in lopo_res.items() if k != "per_project"},
        "mixed_kfold_baseline": mixed,
        "project_fingerprint_control": ctrl,
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    pd.DataFrame(lopo_res["per_project"]).to_csv(out / "lopo_per_project.csv", index=False)
    (pd.crosstab(meta.site_std, meta.project)).to_csv(out / "project_by_site.csv")
    plot_confusion(lopo_res["confusion_matrix"], lopo_res["labels"],
                   out / "lopo_confusion.png")

    print("\n===== SUMMARY =====")
    print(f"LOPO (honest, unseen projects): balanced_acc="
          f"{lopo_res['pooled_balanced_accuracy']:.3f}  macro_f1={lopo_res['pooled_macro_f1']:.3f}  "
          f"n_held_out_projects={lopo_res['n_held_out_projects']}")
    print(f"Mixed k-fold baseline (upper bound): balanced_acc="
          f"{mixed['balanced_accuracy']:.3f}  macro_f1={mixed['macro_f1']:.3f}")
    print(f"Project-fingerprint control: {ctrl}")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"[save] {out/'metrics.json'}")


if __name__ == "__main__":
    main()
