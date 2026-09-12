"""Does finer taxonomic resolution help BODY SITE, or just make the STUDY easier to spot?

The professor pushed for genus: 16S is reliable there, and phylum collapses too much
(Prevotella has species with different habitat preferences; Proteobacteria is far too
diverse for the phylum label to mean anything). There is a second reason this became
critical path: a foundation-model direction treats each taxon as a token, and the
vocabulary size differs by ~34x between phylum and genus (see vocab_size_by_rank.py).

For each rank this runs the real pipeline (`main.py`, via subprocess with a temporary
config) into its own output directory, plus `study_feature_importance.py`. It also
runs a "minus unassigned" variant per rank in-process, reusing the ablation's own
column detector so the two experiments stay consistent.

Run from bodysite_xproject/:
    python experiments/rank_comparison.py --config config.yaml --ranks phylum order
    python experiments/rank_comparison.py --config config.yaml --ranks genus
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation_unassigned import unassigned_columns  # noqa: E402
from data import load_dataset  # noqa: E402
from validate import audit_design, lopo, mixed_cv_baseline, project_control  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Genus has ~4.6k features; permutation importance there is n_features x n_repeats
# full predicts, so the budget is reduced. This is recorded in the output table --
# never silently swapped for MDI.
PERM_BUDGET = {
    "phylum": {"n_repeats": 5, "max_perm_holdout": 5000},
    "order":  {"n_repeats": 5, "max_perm_holdout": 5000},
    "genus":  {"n_repeats": 3, "max_perm_holdout": 3000},
}


def temp_config(base_config, rank, out_dir, tmpdir):
    cfg = dict(base_config)
    cfg["prime"] = {**base_config.get("prime", {}), "rank": rank}
    cfg["feature_level"] = rank
    cfg["out_dir"] = out_dir
    path = Path(tmpdir) / f"config_{rank}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def run(cmd, label):
    print(f"[rank] {label}: {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit(f"{label} failed with code {proc.returncode}")
    print(f"[rank] {label} done in {time.time() - t0:.0f}s")
    return proc.stdout


def minus_unassigned_row(rank, config):
    """Same pipeline metrics with the unassigned/unclassified bins dropped."""
    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    drop = unassigned_columns(X.columns)
    keep = [c for c in X.columns if c not in set(drop)]
    Xc = X[keep]
    print(f"[rank] {rank} minus-unassigned: dropping {len(drop)} cols {drop[:6]}"
          f"{'...' if len(drop) > 6 else ''}")

    y, groups = meta.site_std.values, meta.project.values
    lo = lopo(Xc, y, groups, config)
    mixed = mixed_cv_baseline(Xc, y, config)
    ctrl = project_control(Xc, groups, config)
    chance = 1.0 / len(lo["labels"])
    return {
        "rank": rank,
        "variant": "minus_unassigned",
        "n_features": len(keep),
        "n_classes": len(lo["labels"]),
        "lopo_balacc": round(lo["pooled_balanced_accuracy"], 4),
        "x_chance": round(lo["pooled_balanced_accuracy"] / chance, 3),
        "lopo_macro_f1": round(lo["pooled_macro_f1"], 4),
        "mixed_baseline": round(mixed["balanced_accuracy"], 4),
        "gap": round(mixed["balanced_accuracy"] - lo["pooled_balanced_accuracy"], 4),
        "study_control_acc": round(ctrl.get("accuracy", float("nan")), 4),
        "perm_note": "",
    }


def feature_count(config, rank):
    """main.py's metrics.json does not record the feature count, so read it off the
    cached abundance table header (cheap -- one line)."""
    prime = config.get("prime", {})
    cache = Path(prime.get("cache_dir", "./data/prime"))
    path = ROOT / cache / f"{prime.get('db', 'silva')}_{rank}_{prime.get('type', 'absolute')}.csv"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
    return len(header) - 1  # minus the sample-id column


def row_from_metrics(rank, metrics_path, budget, n_features):
    m = json.loads(Path(metrics_path).read_text())
    lo = m["lopo_honest"]
    chance = 1.0 / len(lo["labels"])
    return {
        "rank": rank,
        "variant": "all_features",
        "n_features": n_features,
        "n_classes": len(lo["labels"]),
        "lopo_balacc": round(lo["pooled_balanced_accuracy"], 4),
        "x_chance": round(lo["pooled_balanced_accuracy"] / chance, 3),
        "lopo_macro_f1": round(lo["pooled_macro_f1"], 4),
        "mixed_baseline": round(m["mixed_kfold_baseline"]["balanced_accuracy"], 4),
        "gap": round(m["mixed_kfold_baseline"]["balanced_accuracy"]
                     - lo["pooled_balanced_accuracy"], 4),
        "study_control_acc": round(m["project_fingerprint_control"].get("accuracy", float("nan")), 4),
        "perm_note": f"n_repeats={budget['n_repeats']}, max_perm_holdout={budget['max_perm_holdout']}",
    }


def check_prevotella(out_dir):
    """The professor named Prevotella specifically: does it matter for body site?"""
    p = Path(out_dir) / "bodysite_feature_importance.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df["rank_pos"] = df["permutation_importance_mean"].rank(ascending=False).astype(int)
    hits = df[df["taxon"].str.contains("Prevotella", case=False, na=False)]
    return hits[["taxon", "permutation_importance_mean", "rank_pos"]].sort_values("rank_pos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ranks", nargs="+", default=["phylum", "order", "genus"])
    ap.add_argument("--skip-importance", action="store_true")
    ap.add_argument("--skip-minus-unassigned", action="store_true")
    ap.add_argument("--skip-main", action="store_true",
                    help="reuse an existing outputs_<rank>/metrics.json instead of re-running "
                         "main.py (for resuming an interrupted run)")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.config))
    shared_out = Path(base["out_dir"])
    shared_out.mkdir(parents=True, exist_ok=True)

    rows = []
    with tempfile.TemporaryDirectory(prefix="rankcmp_") as tmpdir:
        for rank in args.ranks:
            budget = PERM_BUDGET.get(rank, PERM_BUDGET["phylum"])
            out_name = f"outputs_{rank}"
            cfg_path = temp_config(base, rank, f"./{out_name}", tmpdir)
            print(f"\n=== RANK: {rank} -> ./{out_name} ===")

            metrics_path = ROOT / out_name / "metrics.json"
            if args.skip_main:
                if not metrics_path.exists():
                    raise SystemExit(f"--skip-main needs an existing {metrics_path}")
                print(f"[rank] {rank}/main.py skipped, reusing {metrics_path}")
            else:
                run([sys.executable, "main.py", "--config", str(cfg_path)], f"{rank}/main.py")
            rows.append(row_from_metrics(rank, metrics_path, budget,
                                         feature_count(base, rank)))

            if not args.skip_importance:
                run([sys.executable, "experiments/study_feature_importance.py",
                     "--config", str(cfg_path),
                     "--n-repeats", str(budget["n_repeats"]),
                     "--max-perm-holdout", str(budget["max_perm_holdout"])],
                    f"{rank}/study_feature_importance.py")

            if not args.skip_minus_unassigned:
                cfg = yaml.safe_load(cfg_path.read_text())
                rows.append(minus_unassigned_row(rank, cfg))

            if rank == "genus":
                prev = check_prevotella(ROOT / out_name)
                print("\n=== Prevotella in BODY-SITE importance (genus) ===")
                print(prev.to_string(index=False) if prev is not None and len(prev)
                      else "Prevotella not found in the body-site importance table")

    table = pd.DataFrame(rows)
    path = shared_out / "rank_comparison.csv"
    if path.exists():  # merge with previously computed ranks
        prev = pd.read_csv(path)
        table = (pd.concat([prev, table])
                 .drop_duplicates(subset=["rank", "variant"], keep="last"))
    order = {"phylum": 0, "order": 1, "genus": 2}
    table = table.sort_values(["rank", "variant"], key=lambda s: s.map(order).fillna(99)
                              if s.name == "rank" else s)
    table.to_csv(path, index=False)

    print("\n=== RANK COMPARISON ===")
    print(table.to_string(index=False))
    print(f"\n[save] {path}")
    print("\nQuestion: does more resolution help body site, or just make the study "
          "easier to identify? Read lopo_balacc/x_chance against study_control_acc.")


if __name__ == "__main__":
    main()
