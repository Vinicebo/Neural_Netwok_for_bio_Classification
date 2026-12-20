"""Why does the autoencoder latent still identify the study? PRIME, seed 0.

The study control (validate.project_control) is the accuracy of a random forest predicting the
study, in a 3-fold split that mixes studies, over studies with >= 40 samples. Here it is
broken down for A (raw genus), M0 and M2 (round 5 defaults):

1. Floors from labels alone, with no profile: the largest study, the largest study of the
   sample's body site, and the same with the 16S region and the instrument.
2. The score without the American Gut Project (PRJEB11419, 65% of the samples), balanced
   accuracy, and the score within each body site.
3. Whether M2's decoder uses the study it is given: reconstruction error with the true study,
   another study, or none.
4. What the latent encodes: depth, number of detected genera, 16S region, instrument, country.
5. The study control after removing from the latent its linear part in depth, detected genera
   and unassigned share, and then also in the 16S region.

Writes outputs/fingerprint/: study_control.csv, label_floors.csv, decoder_use.csv,
latent_content.csv, design.json.

Section 4's regressions use a shuffled 3-fold. Before 12/12/2026 they used cv=3 without
shuffling on rows grouped by study, so each fold tested on studies it never saw: those R2 values
(README "What the latent carries") measured transfer to new studies, not what the latent holds.
--content-only reruns section 4 alone into outputs/fingerprint/content_shuffled/.

Run from bodysite_xproject/:
    python experiments/fingerprint_diagnosis.py
    python experiments/fingerprint_diagnosis.py --content-only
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from ablation_seeds import seeded  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from paper_methods import load_prime  # noqa: E402
from validate import _rf  # noqa: E402

AGP = "PRJEB11419"
MIN = 40


def folds(y, cfg):
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg["random_state"])


def study_scores(Z, study, cfg):
    """Accuracy and balanced accuracy of predicting the study, as validate.project_control."""
    pred = cross_val_predict(_rf(cfg), Z, study, cv=folds(study, cfg))
    return accuracy_score(study, pred), balanced_accuracy_score(study, pred), pred


def label_floor(keys, study, cfg):
    """Predict the largest training-fold study of each key (no profile at all)."""
    keys = pd.Series(keys).astype(str).values
    pred = np.empty(len(study), dtype=object)
    for tr, te in folds(study, cfg).split(keys, study):
        top = pd.Series(study[tr]).groupby(keys[tr]).agg(lambda s: s.value_counts().index[0])
        overall = pd.Series(study[tr]).value_counts().index[0]
        pred[te] = pd.Series(keys[te]).map(top).fillna(overall).values
    return accuracy_score(study, pred), balanced_accuracy_score(study, pred)


def residual(Z, C):
    """Z minus its least-squares fit on the columns of C (fit on all samples, no labels)."""
    return Z - LinearRegression().fit(C, Z).predict(C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--content-only", action="store_true",
                    help="train M0/M2 and run section 4 only, into outputs/fingerprint/content_shuffled/")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = Path("outputs/fingerprint") / ("content_shuffled" if args.content_only else "")
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(open("config.yaml"))
    X, meta, ev, depth, un, cfg = load_prime(argparse.Namespace(smoke=False), config)
    cfg = seeded(cfg, args.seed)

    raw = pd.read_csv("data/prime/sample_metadata.csv", low_memory=False)
    raw = raw.drop_duplicates("Run").set_index("Run")
    for c in ["Variable_Region", "Instrument", "Country"]:
        meta[c] = meta.sample_id.map(raw[c]).fillna("NA").astype(str).values
    meta["log_depth"] = np.log10(depth)
    meta["detected"] = (X.values > 0).sum(axis=1)
    meta["unassigned"] = un

    # samples of the study control: scored samples of studies with >= MIN of them
    m_ev = meta[ev].reset_index(drop=True)
    big = m_ev.project.value_counts().loc[lambda s: s >= MIN].index
    sc = m_ev.project.isin(big).values
    ms = m_ev[sc].reset_index(drop=True)
    study = ms.project.values
    print(f"[fp] study control: {len(ms)} samples, {len(big)} studies; American Gut "
          f"{(study == AGP).mean():.3f} of samples", flush=True)

    floors = []
    for name, keys in [] if args.content_only else [("none (largest study)", np.zeros(len(ms))),
                       ("body site", ms.site_std),
                       ("body site + 16S region", ms.site_std + "|" + ms.Variable_Region),
                       ("body site + 16S region + instrument",
                        ms.site_std + "|" + ms.Variable_Region + "|" + ms.Instrument),
                       ("body site + 16S region + instrument + country",
                        ms.site_std + "|" + ms.Variable_Region + "|" + ms.Instrument + "|" + ms.Country)]:
        acc, bal = label_floor(keys.values if hasattr(keys, "values") else keys, study, cfg)
        noagp = study != AGP
        acc2, _ = label_floor(np.asarray(keys)[noagp], study[noagp], cfg)
        floors.append({"labels_only": name, "accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
                       "accuracy_without_agp": round(acc2, 4)})
        print(f"  [floor] {floors[-1]}", flush=True)
    if not args.content_only:
        pd.DataFrame(floors).to_csv(out / "label_floors.csv", index=False)

    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    x_t = torch.from_numpy(transform(X, DEFAULT["transform"]))
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    reps, models = {"A": X.values[ev][sc].astype(np.float32)}, {}
    for v in ["M0", "M2"]:
        model, secs, _ = train(x_t, s_t, len(studies), {**DEFAULT, "variant": v}, args.seed, [],
                               verbose=False)
        model.eval()
        models[v] = model
        reps[v] = model.encode(x_t).numpy()[ev][sc]
        print(f"[fp] trained {v} in {secs:.0f}s", flush=True)

    if args.content_only:
        content_section(reps, ms, cfg, args.seed, out)
        return

    # 3. does M2's decoder use the study?
    rng = np.random.default_rng(args.seed)
    idx = torch.from_numpy(np.flatnonzero(ev))
    xe, se = x_t[idx], s_t[idx]
    with torch.no_grad():
        dec = []
        for v in ["M0", "M2"]:
            z = models[v].encode(xe)
            for cond, s in [("true study", se),
                            ("another study", torch.from_numpy(rng.permutation(se.numpy()))),
                            ("no study (zero vector)", None)]:
                if v == "M0" and cond != "true study":
                    continue
                if v == "M2":
                    oh = (torch.zeros(len(z), len(studies)) if s is None
                          else torch.nn.functional.one_hot(s, len(studies)).float())
                    rec = models[v].dec(torch.cat([z, oh], 1))
                else:
                    rec = models[v].dec(z)
                mse = torch.mean((rec - xe) ** 2).item()
                dec.append({"model": v, "decoder_given": cond, "reconstruction_mse": round(mse, 5)})
                print(f"  [decoder] {dec[-1]}", flush=True)
    pd.DataFrame(dec).to_csv(out / "decoder_use.csv", index=False)

    # 1-2, 5. study control, broken down
    tech = ms[["log_depth", "detected", "unassigned"]].values
    region = pd.get_dummies(ms.Variable_Region).values.astype(float)
    rows = []
    noagp = study != AGP
    variants = [("A", reps["A"])] + [(v, reps[v]) for v in ["M0", "M2"]] + \
        [(f"{v}, depth/detected/unassigned removed", residual(reps[v], tech)) for v in ["M0", "M2"]] + \
        [(f"{v}, + 16S region removed", residual(reps[v], np.hstack([tech, region])))
         for v in ["M0", "M2"]]
    for name, Z in variants:
        acc, bal, _ = study_scores(Z, study, cfg)
        acc2, bal2, _ = study_scores(Z[noagp], study[noagp], cfg)
        within = []
        for site, g in ms.groupby("site_std"):
            if g.project.nunique() >= 2:
                i = g.index.values
                within.append({"site": site, "n": len(i),
                               "acc": study_scores(Z[i], study[i], cfg)[0]})
        w = pd.DataFrame(within)
        rows.append({"representation": name, "accuracy": round(acc, 4),
                     "balanced_accuracy": round(bal, 4),
                     "accuracy_without_agp": round(acc2, 4),
                     "balanced_accuracy_without_agp": round(bal2, 4),
                     "within_site_mean_accuracy": round(w.acc.mean(), 4),
                     **{f"within_{r.site}": round(r.acc, 4) for r in w.itertuples()}})
        print(f"  [study] {rows[-1]}", flush=True)
        pd.DataFrame(rows).to_csv(out / "study_control.csv", index=False)

    content_section(reps, ms, cfg, args.seed, out)

    (out / "design.json").write_text(json.dumps({
        "seed": args.seed, "n_study_control": int(len(ms)), "n_studies": int(len(big)),
        "agp_share": round(float((study == AGP).mean()), 4),
        "n_studies_by_sites": ms.groupby("project").site_std.nunique().value_counts().to_dict()},
        indent=2, default=int))


def content_section(reps, ms, cfg, seed, out):
    """4. What the latent encodes (shuffled 3-fold, mixing studies)."""
    content = []
    for v in ["M0", "M2"]:
        Z = reps[v]
        for target in ["log_depth", "detected", "unassigned"]:
            y = ms[target].values
            p = cross_val_predict(RandomForestRegressor(n_estimators=100, n_jobs=-1,
                                                        random_state=seed), Z, y,
                                  cv=KFold(3, shuffle=True, random_state=seed))
            content.append({"model": v, "target": target, "metric": "R2", "value": round(r2_score(y, p), 4)})
        for target in ["Variable_Region", "Instrument", "Country", "site_std"]:
            y = ms[target].values
            p = cross_val_predict(_rf(cfg), Z, y, cv=folds(y, cfg))
            content.append({"model": v, "target": target, "metric": "balanced_accuracy",
                            "value": round(balanced_accuracy_score(y, p), 4),
                            "chance": round(1 / pd.Series(y).nunique(), 4)})
        print(pd.DataFrame(content).tail(7).to_string(index=False), flush=True)
    pd.DataFrame(content).to_csv(out / "latent_content.csv", index=False)


if __name__ == "__main__":
    main()
