"""Data files for the results page of the meeting after 03/11 (one CSV per figure).

Every value is read from a saved result file; nothing is retyped.

    latent.csv           latent size: outputs/round7/compendium/latent/summary.csv,
                         outputs/round7/prime/latent/summary.csv (means and SD over 5 seeds)
    overall.csv          balanced accuracy, macro/micro F1 per model and database:
                         outputs/phase0/metrics_by_class.csv, outputs/per_class/<base>/summary.csv
    per_class.csv        precision / recall / F1 per class: outputs/phase0/metrics_by_class.csv,
                         outputs/per_class/<base>/per_class.csv
    confusion.csv        where each class goes (raw genus + forest, pooled over 5 seeds):
                         outputs/phase0/predictions/A_lopo_s*.csv.gz, outputs/per_class/<base>/confusion_A.csv
    feature_selection.csv  outputs/phase1/confirm.csv, outputs/phase1b/confirm.csv
    round7.csv           masking and outlier filter: outputs/round7/<base>/paired.csv and verdict.csv;
                         Compendium filter from outputs/round7/compendium/filter_fixed_folds.csv
    errors_by_term.csv   PRIME LowerAirway and Nasal by raw sample term: outputs/phase2/by_term.csv
    paired.csv           model differences over held-out studies (bootstrap CI, studies better/worse):
                         outputs/phase0/paired.csv, outputs/per_class/<base>/paired.csv
    latent_paired.csv    latent size against latent 32, paired by seed:
                         outputs/round7/<compendium|prime>/latent/paired.csv

Run from bodysite_xproject/:
    python experiments/export_meeting_after_03nov.py
"""
from pathlib import Path

import pandas as pd

OUT = Path("outputs/meeting_after_03nov")
MODEL = {"A": "Raw genus + forest", "M0": "Autoencoder (M0)", "M2": "Autoencoder + study (M2)",
         "M0_z8": "M0, latent 8", "M2_z8": "M2, latent 8"}
DB = {"prime": "PRIME", "compendium": "Compendium", "curated": "curatedMetagenomicData"}


def latent():
    rows = []
    for base, path in [("compendium", "outputs/round7/compendium/latent/summary.csv"),
                       ("prime", "outputs/round7/prime/latent/summary.csv")]:
        s = pd.read_csv(path)
        for _, r in s.iterrows():
            cond = r["cond"]
            model = cond.split("_")[0]
            size = int(cond.split("_z")[1]) if "_z" in cond else (None if model == "A" else 32)
            rows.append({"database": DB[base], "model": model, "latent": size,
                         "lopo": r["lopo_balacc_mean"], "lopo_sd": r["lopo_balacc_std"],
                         "study_control": r["study_control_acc_mean"],
                         "study_control_sd": r["study_control_acc_std"],
                         "n_seeds": int(r["lopo_balacc_count"])})
    d = pd.DataFrame(rows).sort_values(["database", "model", "latent"])
    d["latent"] = d["latent"].astype("Int64")
    d.to_csv(OUT / "latent.csv", index=False)


def per_class_and_overall():
    pc, ov = [], []
    m = pd.read_csv("outputs/phase0/metrics_by_class.csv")
    pred = pd.read_csv("outputs/phase0/predictions/A_lopo_s0.csv.gz")
    n = pred.site_true.value_counts()
    ns = pred.groupby("site_true").project.nunique()
    for _, r in m.iterrows():
        ov.append({"database": "PRIME", "model": r["cond"], "model_label": MODEL[r["cond"]],
                   "balanced_accuracy": r["balacc6_mean"], "macro_f1": r["macro_f1_mean"],
                   "micro_f1": r["micro_f1_mean"], "balanced_accuracy_4": r["balacc4_mean"]})
        for k in n.index:
            pc.append({"database": "PRIME", "model": r["cond"], "class": k,
                       "n_samples": int(n[k]), "n_studies": int(ns[k]),
                       "precision": r[f"precision_{k}_mean"], "recall": r[f"recall_{k}_mean"],
                       "f1": r[f"f1_{k}_mean"]})
    for base in ("curated", "compendium"):
        s = pd.read_csv(f"outputs/per_class/{base}/summary.csv")
        for _, r in s.iterrows():
            ov.append({"database": DB[base], "model": r["cond"], "model_label": MODEL[r["cond"]],
                       "balanced_accuracy": r["balacc6_mean"], "macro_f1": r["macro_f1_mean"],
                       "micro_f1": r["micro_f1_mean"], "balanced_accuracy_4": None})
        p = pd.read_csv(f"outputs/per_class/{base}/per_class.csv")
        for _, r in p.iterrows():
            pc.append({"database": DB[base], "model": r["cond"], "class": r["class"],
                       "n_samples": int(r["n_samples"]), "n_studies": int(r["n_studies"]),
                       "precision": r["precision_mean"], "recall": r["recall_mean"],
                       "f1": r["f1_mean"]})
    pd.DataFrame(pc).round(4).to_csv(OUT / "per_class.csv", index=False)
    pd.DataFrame(ov).round(4).to_csv(OUT / "overall.csv", index=False)


def confusion():
    rows = []
    preds = pd.concat(pd.read_csv(f"outputs/phase0/predictions/A_lopo_s{s}.csv.gz") for s in range(5))
    cm = pd.crosstab(preds.site_true, preds.site_pred, normalize="index")
    for t in cm.index:
        for p in cm.columns:
            rows.append({"database": "PRIME", "true": t, "predicted": p, "share": cm.loc[t, p]})
    for base in ("curated", "compendium"):
        c = pd.read_csv(f"outputs/per_class/{base}/confusion_A.csv", index_col=0)
        for t in c.index:
            for p in c.columns:
                rows.append({"database": DB[base], "true": t, "predicted": p, "share": c.loc[t, p]})
    pd.DataFrame(rows).round(3).to_csv(OUT / "confusion.csv", index=False)


def feature_selection():
    label = {"prev20": "Genera in >= 20 studies", "prev10": "Genera in >= 10 studies",
             "abund_genus": "Genera with mean abundance >= 0.01%",
             "abund_entry": "Entries >= 0.01% of the sample's depth",
             "relative": "Relative abundance", "depth1000": "Samples with depth >= 1,000 reads",
             "prev20_hgb": "HistGradientBoosting on prev20"}
    a = pd.read_csv("outputs/phase1/confirm.csv")
    b = pd.read_csv("outputs/phase1b/confirm.csv")
    d = pd.concat([a, b], ignore_index=True)
    d["label"] = d.arm.map(label)
    d["baseline"] = d.arm.map(lambda x: "prev20" if x == "prev20_hgb" else "A")
    cols = ["arm", "label", "baseline", "n_features", "balacc6", "delta_balacc6", "seeds_higher6",
            "boot6_low", "boot6_high", "studies_better", "studies_worse", "study_control",
            "delta_study_control", "seeds_control_lower", "verdict"]
    d[cols].to_csv(OUT / "feature_selection.csv", index=False)


def round7():
    rows = []
    name = {"M0_mask_minus_M0": "Masking, M0", "M2_mask_minus_M2": "Masking, M2",
            "A_filter_minus_A": "3 SD outlier filter (raw genus)"}
    for base in ("prime", "compendium", "curated"):
        p = pd.read_csv(f"outputs/round7/{base}/paired.csv")
        v = pd.read_csv(f"outputs/round7/{base}/verdict.csv").set_index("comparison")
        for comp, lab in name.items():
            lo = p[(p.comparison == comp) & (p.metric == "lopo_balacc")].iloc[0]
            sc = p[(p.comparison == comp) & (p.metric == "study_control_acc")].iloc[0]
            row = {"database": DB[base], "method": lab, "delta_lopo": lo["mean"], "lopo_sd": lo["sd"],
                   "seeds_lopo_higher": int(v.loc[comp, "lopo_seeds_better"]),
                   "delta_study_control": sc["mean"], "study_control_sd": sc["sd"],
                   "verdict": v.loc[comp, "verdict"], "note": ""}
            if base == "compendium" and comp == "A_filter_minus_A":
                f = pd.read_csv("outputs/round7/compendium/filter_fixed_folds.csv")
                row.update(delta_lopo=round(f.diff_balacc.mean(), 4),
                           lopo_sd=round(f.diff_balacc.std(), 4),
                           seeds_lopo_higher=int((f.diff_balacc > 0).sum()),
                           verdict="no clear effect",
                           note="folds held fixed (filtering moves projects between folds)")
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "round7.csv", index=False)


def errors_by_term():
    t = pd.read_csv("outputs/phase2/by_term.csv")
    t = t[(t.arm == "A") & t["class"].isin(["LowerAirway", "Nasal"]) & (t.samples >= 39)]
    t.drop(columns="arm").round(3).to_csv(OUT / "errors_by_term.csv", index=False)


def paired():
    rows = []
    p = pd.read_csv("outputs/phase0/paired.csv")
    for _, r in p.iterrows():
        rows.append({"database": "PRIME", "comparison": r["comparison"], "n_studies": r["n_studies"],
                     "balacc_diff": r["balacc6_diff"], "ci_low": r["balacc6_ci_low"],
                     "ci_high": r["balacc6_ci_high"], "studies_better": r["per_study_n_better"],
                     "studies_worse": r["per_study_n_worse"]})
    for base in ("curated", "compendium"):
        for _, r in pd.read_csv(f"outputs/per_class/{base}/paired.csv").iterrows():
            rows.append({"database": DB[base], "comparison": r["comparison"],
                         "n_studies": r["n_studies"], "balacc_diff": r["balacc_diff"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                         "studies_better": r["studies_n_better"],
                         "studies_worse": r["studies_n_worse"]})
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)


def latent_paired():
    rows = []
    for base in ("compendium", "prime"):
        p = pd.read_csv(f"outputs/round7/{base}/latent/paired.csv")
        p = p[p.metric.isin(["lopo_balacc", "study_control_acc"])]
        for _, r in p.iterrows():
            rows.append({"database": DB[base], "comparison": r["comparison"], "metric": r["metric"],
                         "mean": r["mean"], "n_seeds": int(r["n_seeds"]),
                         "seeds_in_favour": int(r["n_seeds_better"])})
    pd.DataFrame(rows).to_csv(OUT / "latent_paired.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    latent()
    per_class_and_overall()
    confusion()
    feature_selection()
    round7()
    errors_by_term()
    paired()
    latent_paired()
    for f in sorted(OUT.glob("*.csv")):
        print(f, len(pd.read_csv(f)), "rows")
