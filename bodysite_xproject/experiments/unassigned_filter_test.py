"""Sensitivity test (round 5, Task 1): drop the studies with more than 70% unassigned reads.

No filter has been decided: 70% is a cutoff we propose to test, so config.yaml keeps
max_unassigned_fraction: null and this script switches it on in temporary configs only.
The share is of ALL the study's reads (summed over its samples), under two definitions
(data.unassigned_read_columns):
  no_domain   completely unassigned ('Unassigned;__')
  no_phylum   not assigned to a phylum (also 'd__Bacteria;__', 'd__Eukaryota;__', 'd__Archaea;__')

For each definition and rank:
  A  main.py with the filter on (subprocess; writes its own metrics.json)
  B  the same samples without the ';__' columns (ablation condition B), seed 42, in-process
The rows without the filter are read from the published outputs, not recomputed:
  A  outputs/metrics.json, outputs_genus/metrics.json
  B  outputs_ablation/ablation_summary.csv, outputs_ablation_genus/ablation_summary.csv

Outputs (outputs_filter70/):
  <definition>_<rank>/   main.py outputs with the filter on
  summary.csv            before x after per rank, definition and condition
  design.json            removed studies and studies per body site, per definition and rank
  checkpoint.jsonl       condition B results (genus runs are long; the script resumes)

Run from bodysite_xproject/:
    python experiments/unassigned_filter_test.py --ranks phylum genus
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition, unassigned_columns)
from exclude_low_quality import MIN_ROWS, rank_config  # noqa: E402

CUTOFF = 0.70
DEFINITIONS = ["no_domain", "no_phylum"]
METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc"]


def published_dir(base, rank):
    return Path(base["out_dir"]) if rank == "phylum" else Path(f"outputs_{rank}")


def row_from_metrics(rank, filt, path):
    m = json.loads(Path(path).read_text())
    lo = m["lopo_honest"]
    mixed = m["mixed_kfold_baseline"]["balanced_accuracy"]
    n_studies = m.get("n_studies")
    if n_studies is None:   # metrics.json written before round 5 has no study count
        n_studies = pd.read_csv(Path(path).parent / "project_by_site.csv", index_col=0).shape[1]
    return {"rank": rank, "filter": filt, "condition": "A", "n_studies": int(n_studies),
            "n_samples": m["n_samples"], "n_features": None,
            "lopo_balacc": round(lo["pooled_balanced_accuracy"], 4),
            "lopo_macro_f1": round(lo["pooled_macro_f1"], 4),
            "mixed_baseline": round(mixed, 4),
            "gap": round(mixed - lo["pooled_balanced_accuracy"], 4),
            "study_control_acc": round(m["project_fingerprint_control"]["accuracy"], 4),
            "n_held_out_projects": lo["n_held_out_projects"],
            "removed_studies": "|".join(r["project"] for r in m.get("removed_unassigned_studies", [])),
            "source": str(path)}


def published_ablation(rank):
    abl = Path("outputs_ablation") if rank == "phylum" else Path(f"outputs_ablation_{rank}")
    s = pd.read_csv(abl / "ablation_summary.csv")
    return abl, s[s.normalization == "none"].set_index("condition")


def published_b(rank, before_a):
    abl, s = published_ablation(rank)
    s = s.loc["B_minus_unassigned"]
    return {**before_a, "condition": "B", "n_features": int(s.n_features),
            **{k: float(s[k]) for k in METRICS}, "n_held_out_projects": int(s.n_held_out_projects),
            "source": str(abl / "ablation_summary.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ranks", nargs="+", default=["phylum", "genus"])
    ap.add_argument("--definitions", nargs="+", default=DEFINITIONS, choices=DEFINITIONS)
    ap.add_argument("--out-dir", default="./outputs_filter70")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    base = yaml.safe_load(open(args.config))
    if base.get("max_unassigned_fraction") is not None:
        raise SystemExit("config.yaml must keep the filter off (max_unassigned_fraction: null); "
                         "this script switches it on in temporary configs")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.jsonl"
    done = load_checkpoint(ckpt_path)
    design_path = out / "design.json"
    design = json.loads(design_path.read_text()) if design_path.exists() else {}

    rows = []
    keep_awake(True)
    try:
        with tempfile.TemporaryDirectory(prefix="filter70_") as tmpdir:
            for rank in args.ranks:
                n_features = int(published_ablation(rank)[1].loc["A_baseline", "n_features"])
                before = row_from_metrics(rank, "none", published_dir(base, rank) / "metrics.json")
                before["n_features"] = n_features
                rows += [before, published_b(rank, before)]
                before_sites = json.loads((published_dir(base, rank) / "metrics.json")
                                          .read_text())["projects_per_site"]
                for definition in args.definitions:
                    filt = f"{definition}>{CUTOFF:.2f}"
                    run_dir = out / f"{definition}_{rank}"
                    cfg = rank_config(base, rank)
                    cfg.update(max_unassigned_fraction=CUTOFF, unassigned_definition=definition,
                               out_dir=f"./{run_dir.as_posix()}")
                    cfg_path = Path(tmpdir) / f"config_{definition}_{rank}.yaml"
                    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

                    # A: the real pipeline, with the filter on
                    metrics_path = run_dir / "metrics.json"
                    if metrics_path.exists() and json.loads(metrics_path.read_text()).get(
                            "max_unassigned_fraction") == CUTOFF:
                        print(f"[filter70] {filt}/{rank}/A: reusing {metrics_path}")
                    else:
                        print(f"\n[filter70] {filt}/{rank}/A: main.py")
                        t0 = time.time()
                        proc = subprocess.run([sys.executable, "main.py", "--config",
                                               str(cfg_path)], cwd=ROOT)
                        if proc.returncode != 0:
                            raise SystemExit(f"main.py failed for {filt}/{rank}")
                        print(f"[filter70] main.py done in {time.time() - t0:.0f}s")
                    a = {**row_from_metrics(rank, filt, metrics_path), "n_features": n_features}
                    mj = json.loads(metrics_path.read_text())
                    design[f"{definition}|{rank}"] = {
                        "cutoff": CUTOFF, "definition": definition,
                        "removed": mj["removed_unassigned_studies"],
                        "n_studies_before": before["n_studies"], "n_studies_after": a["n_studies"],
                        "n_samples_before": before["n_samples"], "n_samples_after": a["n_samples"],
                        "projects_per_site_before": before_sites,
                        "projects_per_site_after": mj["projects_per_site"],
                        "eligible_sites_after": mj["eligible_sites"]}
                    design_path.write_text(json.dumps(design, indent=2))

                    # B: same samples, ';__' columns dropped, seed 42
                    key = f"{definition}|{rank}|B"
                    rec = done.get(key)
                    if rec and rec["n_samples"] == a["n_samples"]:
                        print(f"[filter70] {key}: from checkpoint")
                        b = rec["row"]
                    else:
                        X, meta = load_dataset(cfg)
                        if len(X) < MIN_ROWS.get(rank, 0):
                            raise SystemExit(f"[filter70] only {len(X)} samples at {rank} -- "
                                             "the cache file looks truncated")
                        _, eligible = audit_design(meta, cfg["min_projects_per_site"])
                        m = meta.site_std.isin(eligible).values
                        X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
                        assert len(meta) == a["n_samples"]
                        row, lo = run_condition(X, meta, cfg, f"B/{filt}",
                                                unassigned_columns(X.columns), "none")
                        b = {**a, "condition": "B", "n_features": row["n_features"],
                             **{k: row[k] for k in METRICS},
                             "n_held_out_projects": row["n_held_out_projects"],
                             "source": "computed (seed 42)"}
                        append_checkpoint(ckpt_path, {"key": key, "n_samples": a["n_samples"],
                                                      "row": b})
                        del X, meta
                    rows += [a, b]
    finally:
        keep_awake(False)

    table = pd.DataFrame(rows)
    path = out / "summary.csv"
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[~old["rank"].isin(args.ranks)], table], ignore_index=True)
    table.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print("\n=== before x after ===")
    print(table.drop(columns=["source"]).to_string(index=False))
    print(f"[save] {path}")


if __name__ == "__main__":
    main()
