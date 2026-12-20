"""The model on curatedMetagenomicData: body site in new studies (round 6 delivery).

Same test as PRIME in round 5, with nothing from scDifformer: A (raw genus), M0 (plain
autoencoder) and M2 (decoder conditioned on the study), 5 paired seeds, one study held out at a
time, body sites with >= 5 studies. Input is MetaPhlAn3 relative abundance in percent; A uses it
as it is, M0 and M2 use log1p(abundance / total x 10^4). Pre-training uses every sample, without
body-site labels. Never merged with PRIME or the Compendium.

Needs outputs/round7/curated/ from experiments/curated_load.py.

Writes outputs/round6/curated/: model_runs.csv, model_summary.csv, model_paired.csv,
model_per_site.csv, negative_control.csv, design.json.

Run from bodysite_xproject/:
    python experiments/curated_model.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from scipy.stats import ttest_rel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import run_condition  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from paper_methods import load_curated, negative_lopo  # noqa: E402

METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc"]
BETTER = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = Path("outputs/round6/curated")
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(open(args.config))

    X, meta, ev, _, _, cfg = load_curated(argparse.Namespace(smoke=False), config)
    meta_ev = meta[ev].reset_index(drop=True)
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    x_t = torch.from_numpy(transform(X, DEFAULT["transform"]))
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)

    def representation(name, seed):
        if name == "A":
            return pd.DataFrame(X.values[ev], columns=X.columns).astype(np.float32)
        model, _, _ = train(x_t, s_t, len(studies), {**DEFAULT, "variant": name}, seed, [],
                            verbose=False)
        return pd.DataFrame(model.encode(x_t).numpy()[ev],
                            columns=[f"z{j}" for j in range(DEFAULT["latent"])])

    rows, recall = [], []
    for seed in args.seeds:
        for name in ["A", "M0", "M2"]:
            row, lo = run_condition(representation(name, seed), meta_ev, seeded(cfg, seed),
                                    f"{name}/s{seed}", [], "none")
            rows.append({**row, "cond": name, "seed": seed})
            cm = np.array(lo["confusion_matrix"])
            for i, site in enumerate(lo["labels"]):
                recall.append({"cond": name, "seed": seed, "site": site,
                               "n_scored": int(cm[i].sum()),
                               "recall": cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "model_runs.csv", index=False)
    summ = runs.groupby("cond")[METRICS].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "model_summary.csv")
    rec = pd.DataFrame(recall)
    rec.groupby(["cond", "site"]).agg(n_scored=("n_scored", "first"), recall_mean=("recall", "mean"),
                                      recall_sd=("recall", "std")).round(4).to_csv(out / "model_per_site.csv")

    paired = []
    for a, b in [("M2", "A"), ("M2", "M0"), ("M0", "A")]:
        da, db = runs[runs.cond == a].set_index("seed"), runs[runs.cond == b].set_index("seed")
        for m in METRICS:
            d = da[m] - db[m]
            sign = BETTER.get(m)
            paired.append({"comparison": f"{a}_minus_{b}", "metric": m, "n_seeds": len(d),
                           "mean": round(d.mean(), 4), "sd": round(d.std(ddof=1), 4),
                           "n_seeds_better": int((np.sign(d) == sign).sum()) if sign else None,
                           "paired_t_p": round(float(ttest_rel(da[m], db[m]).pvalue), 4)})
    pd.DataFrame(paired).to_csv(out / "model_paired.csv", index=False)

    neg = []
    for name in ["A", "M2"]:
        ba, f1 = negative_lopo(representation(name, 0), meta_ev, "site_std", seeded(cfg, 0),
                               "curated", None, 0)
        neg.append({"condition": name, "seed": 0, "balacc": round(ba, 4), "macro_f1": round(f1, 4),
                    "chance": round(1 / meta_ev.site_std.nunique(), 4)})
    pd.DataFrame(neg).to_csv(out / "negative_control.csv", index=False)

    (out / "design.json").write_text(json.dumps({
        "n_pretrain": len(X), "n_pretrain_projects": len(studies), "n_taxa": X.shape[1],
        "n_scored": int(ev.sum()), "n_scored_projects": int(meta_ev.project.nunique()),
        "sites": sorted(meta_ev.site_std.unique()), "seeds": args.seeds}, indent=2))
    print(summ.T.to_string())
    print(pd.DataFrame(paired).to_string(index=False))
    print(rec.groupby(["cond", "site"]).recall.mean().round(3).unstack().to_string())
    print(pd.DataFrame(neg).to_string(index=False))


if __name__ == "__main__":
    main()
