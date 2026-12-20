"""Phase 2 of audit_and_methods.md: where the body-site errors sit, by raw PRIME term.

No model is trained. The saved LOPO predictions (seeds 0-4) of A (raw genus, phase 0) and prev20
(phase 1) are joined with each sample's raw `Body_Site` term from data/prime/sample_metadata.csv.

Writes outputs/phase2/:
    by_term.csv       per arm, class and raw term: samples, studies, recall and the share of each
                      predicted class (mean over seeds)
    by_study.csv      per arm and held-out study of LowerAirway or Nasal: samples, terms, recall
    tissue.csv        per arm and class: recall of tissue samples against the others. A tissue
                      sample is a term containing tissue, biopsy, tumo(u)r, mucosa or carcinoma
    rescored.csv      balanced accuracy with the predictions unchanged, scored on subsets that a
                      label scheme would keep (a lower bound on what retraining could change)

Run from bodysite_xproject/:
    python experiments/phase2_labels.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

OUT = Path("outputs/phase2")
ARMS = {"A": Path("outputs/phase0/predictions/A_lopo_s{s}.csv.gz"),
        "prev20": Path("outputs/phase1/predictions/prev20_lopo_s{s}.csv.gz")}
SEEDS = range(5)
TISSUE = re.compile(r"tissue|biops|tumou?r|mucosa|carcinoma", re.I)


def load(arm):
    meta = pd.read_csv("data/prime/sample_metadata.csv", usecols=["Run", "Body_Site"],
                       low_memory=False).rename(columns={"Run": "sample_id", "Body_Site": "term"})
    parts = []
    for s in SEEDS:
        p = pd.read_csv(str(ARMS[arm]).format(s=s))
        p["seed"] = s
        parts.append(p)
    p = pd.concat(parts, ignore_index=True).merge(meta, on="sample_id", how="left")
    p["term"] = p.term.fillna("(missing)").str.strip()
    p["tissue"] = p.term.str.contains(TISSUE)
    p["correct"] = p.site_true == p.site_pred
    return p


def by_term(p, arm):
    rows = []
    for (c, t), d in p.groupby(["site_true", "term"]):
        share = d.site_pred.value_counts(normalize=True)
        rows.append({"arm": arm, "class": c, "term": t, "samples": d.sample_id.nunique(),
                     "studies": d.project.nunique(), "recall": round(d.correct.mean(), 4),
                     **{f"to_{k}": round(v, 3) for k, v in share.items()}})
    return rows


def by_study(p, arm):
    rows = []
    for (c, pr), d in p[p.site_true.isin(["LowerAirway", "Nasal"])].groupby(["site_true", "project"]):
        top = d.site_pred.value_counts(normalize=True)
        rows.append({"arm": arm, "class": c, "project": pr, "samples": d.sample_id.nunique(),
                     "sites_in_study": p[p.project == pr].site_true.nunique(),
                     "terms": "; ".join(f"{k} ({v})" for k, v in
                                        d.drop_duplicates("sample_id").term.value_counts().items()),
                     "recall": round(d.correct.mean(), 4),
                     "most_predicted": f"{top.index[0]} ({top.iloc[0]:.2f})"})
    return rows


def tissue(p, arm):
    rows = []
    for c, d in p.groupby("site_true"):
        for flag, e in d.groupby("tissue"):
            rows.append({"arm": arm, "class": c, "tissue": bool(flag),
                         "samples": e.sample_id.nunique(), "studies": e.project.nunique(),
                         "recall": round(e.correct.mean(), 4)})
    return rows


def rescored(p, arm):
    """Balanced accuracy (mean over seeds) on subsets; predictions unchanged."""
    la = p.site_true == "LowerAirway"
    low = p.term.str.lower()
    keep_la = low.str.contains("sputum|bal|bronch") & ~p.tissue
    nasopharynx = low.str.contains("nasopharyn")
    subsets = {
        "all (6 classes)": pd.Series(True, index=p.index),
        "LowerAirway: sputum, BAL and bronchus only": ~la | keep_la,
        "no tissue samples": ~p.tissue,
        "no LowerAirway (5 classes)": ~la,
        "Nasal: nasopharynx only": (p.site_true != "Nasal") | nasopharynx,
        "Nasal: no nasopharynx": (p.site_true != "Nasal") | ~nasopharynx,
    }
    rows = []
    for name, m in subsets.items():
        d = p[m]
        vals = [balanced_accuracy_score(e.site_true, e.site_pred) for _, e in d.groupby("seed")]
        rec = d.groupby("site_true").correct.mean()
        rows.append({"arm": arm, "subset": name, "samples": d.sample_id.nunique(),
                     "balacc": round(float(np.mean(vals)), 4),
                     "recall_LowerAirway": round(rec.get("LowerAirway", np.nan), 4),
                     "recall_Nasal": round(rec.get("Nasal", np.nan), 4)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {k: [] for k in ("by_term", "by_study", "tissue", "rescored")}
    for arm in ARMS:
        p = load(arm)
        print(f"[p2] {arm}: {p.sample_id.nunique()} samples, "
              f"{p.term.eq('(missing)').sum()} rows without a term", flush=True)
        out["by_term"] += by_term(p, arm)
        out["by_study"] += by_study(p, arm)
        out["tissue"] += tissue(p, arm)
        out["rescored"] += rescored(p, arm)
    for k, rows in out.items():
        d = pd.DataFrame(rows).fillna(0) if k == "by_term" else pd.DataFrame(rows)
        d.to_csv(OUT / f"{k}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    bt = pd.read_csv(OUT / "by_term.csv")
    print(bt[bt["class"].isin(["LowerAirway", "Nasal"])].to_string(index=False))
    print(pd.read_csv(OUT / "by_study.csv").to_string(index=False))
    print(pd.read_csv(OUT / "tissue.csv").to_string(index=False))
    print(pd.read_csv(OUT / "rescored.csv").to_string(index=False))


if __name__ == "__main__":
    main()
