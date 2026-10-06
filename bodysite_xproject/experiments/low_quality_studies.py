"""Low-quality studies: zero Firmicutes or >40% unassigned reads (22/09 meeting).

Formalizes the ad-hoc check from round 3 so it can be rerun. Per study (eligible samples only,
6 body sites): mean unassigned fraction, Firmicutes / Bacteroidota / Proteobacteria, depth and
PRIME protocol metadata. A study is flagged when its mean unassigned fraction is above the
professor's 40% cutoff or its mean Firmicutes is exactly zero.

Writes:
    outputs/unassigned_by_study.csv       every study: n, mean unassigned, median depth
    outputs/low_quality_studies.csv       the flagged studies (read by export_round3_workbook.py)
    outputs/low_quality_reference.json    reference values for gut samples in the other studies

Run from bodysite_xproject/:
    python experiments/low_quality_studies.py --config config.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402

CUTOFF = 0.40
F, B, P = ("d__Bacteria;p__Firmicutes", "d__Bacteria;p__Bacteroidota",
           "d__Bacteria;p__Proteobacteria")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)
    unas = [c for c in X.columns if c.endswith(";__") or c.startswith("Unassigned")]
    print(f"[lowq] unassigned columns: {unas}")

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name", "Variable_Region",
                                        "Instrument", "Country"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    meta["unassigned"] = rel[unas].sum(axis=1).values
    meta["depth"] = X.sum(axis=1).values
    for name, col in [("firmicutes", F), ("bacteroidota", B), ("proteobacteria", P)]:
        meta[name] = rel[col].values

    def mode(s):
        mo = s.dropna().mode()
        return mo.iloc[0] if len(mo) else "Unknown"

    per = meta.groupby("project").agg(
        project_name=("Project_name", mode), n=("Run", "count"),
        unassigned_mean=("unassigned", "mean"), depth_median=("depth", "median"),
        firmicutes=("firmicutes", "mean"))
    per.drop(columns="firmicutes").to_csv(out / "unassigned_by_study.csv")
    flagged = per.index[(per.unassigned_mean > CUTOFF) | (per.firmicutes == 0)]

    rows = []
    for p in per.loc[flagged].sort_values("unassigned_mean", ascending=False).index:
        sm, r = meta[meta.project == p], rel[meta.project == p]
        top = r.mean().sort_values(ascending=False).head(4)
        rows.append({
            "project": p, "name": mode(sm.Project_name), "n": len(sm),
            "body_sites": "|".join(f"{k}:{v}" for k, v in sm.site_std.value_counts().items()),
            "region": mode(sm.Variable_Region), "instrument": mode(sm.Instrument),
            "country": mode(sm.Country), "median_depth": int(sm.depth.median()),
            "unassigned": round(sm.unassigned.mean(), 3),
            "firmicutes": round(sm.firmicutes.mean(), 4),
            "bacteroidota": round(sm.bacteroidota.mean(), 4),
            "proteobacteria": round(sm.proteobacteria.mean(), 3),
            "top4": "; ".join(f"{k.replace('d__Bacteria;p__', '').replace('d__Eukaryota;p__', 'Euk:')}"
                              f"={v:.3f}" for k, v in top.items())})
    lq = pd.DataFrame(rows)
    lq.to_csv(out / "low_quality_studies.csv", index=False)

    gut_other = (meta.site_std == "Gut") & ~meta.project.isin(flagged)
    ref = {"gut_other_studies": {
        "unassigned": round(float(meta.loc[gut_other, "unassigned"].mean()), 4),
        "firmicutes": round(float(meta.loc[gut_other, "firmicutes"].mean()), 3),
        "bacteroidota": round(float(meta.loc[gut_other, "bacteroidota"].mean()), 3)},
        "median_study_unassigned": round(float(per.unassigned_mean.median()), 4),
        "n_flagged_samples": int(meta.project.isin(flagged).sum()),
        "n_eligible_samples": int(len(meta))}
    (out / "low_quality_reference.json").write_text(json.dumps(ref, indent=2))

    pd.set_option("display.width", 220)
    print(lq.drop(columns="top4").to_string(index=False))
    print(json.dumps(ref, indent=2))


if __name__ == "__main__":
    main()
