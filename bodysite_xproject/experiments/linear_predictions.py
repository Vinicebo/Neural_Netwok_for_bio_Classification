"""Per-sample LOPO predictions for the linear controls P0 and P1 (PRIME genus), for the figures.

linear_controls.py saves only the metrics. This reruns LOPO for P0 (PCA fit on every sample, read
from outputs/linear_controls/latents/P0.npy) and P1 (Pipeline(PCA, forest) fit on the training
projects of each fold) with eval_tools.lopo_predictions, and checks that the pooled balanced
accuracy matches the saved runs.csv row of the same seed (to 1e-4).

Writes outputs/linear_controls/predictions/<arm>_lopo_s<seed>.csv.gz, the same columns as
outputs/phase0/predictions (sample_id, project, site_true, site_pred).

Run from bodysite_xproject/:
    python experiments/linear_predictions.py --arms P0 P1 --seed 0
"""
import argparse
import gc
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import eval_tools  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from linear_controls import LATENT, log1p_cp10k_float32  # noqa: E402
from paper_methods import load_prime  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

OUT = Path("outputs/linear_controls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--arms", nargs="+", default=["P0", "P1"], choices=["P0", "P1", "N0"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(OUT / "runs.csv").set_index("condition")

    config = yaml.safe_load(open(args.config))
    X, meta, ev, _, _, cfg = load_prime(SimpleNamespace(smoke=False), config)
    meta_ev = meta[ev].reset_index(drop=True)
    x_lab = log1p_cp10k_float32(X)[ev] if "P1" in args.arms else None
    del X
    gc.collect()
    cfg_s = seeded(cfg, args.seed)

    keep_awake(True)
    try:
        for arm in args.arms:
            path = OUT / "predictions" / f"{arm}_lopo_s{args.seed}.csv.gz"
            if path.exists():
                print(f"[pred] {arm}: exists, skipped")
                continue
            t0 = time.time()
            original = eval_tools._rf
            if arm == "P1":
                eval_tools._rf = lambda c: make_pipeline(
                    PCA(LATENT, svd_solver="randomized", random_state=0),
                    RandomForestClassifier(**c["rf"]))
                Z = x_lab
            else:
                Z = np.load(OUT / "latents" / f"{arm}.npy")[ev]
            try:
                summary, pred = eval_tools.lopo_predictions(Z, meta_ev, cfg_s)
            finally:
                eval_tools._rf = original
            ref = float(saved.loc[f"{arm}/s{args.seed}", "lopo_balacc"])
            got = summary["pooled_balanced_accuracy"]
            ok = abs(got - ref) < 1e-4
            print(f"[pred] {arm} s{args.seed}: LOPO {got:.4f} vs saved {ref:.4f} -> "
                  f"{'matches' if ok else 'DIFFERS'} ({time.time() - t0:.0f}s)")
            if not ok:
                raise SystemExit(f"{arm}: predictions do not reproduce runs.csv")
            pred.to_csv(path, index=False)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
