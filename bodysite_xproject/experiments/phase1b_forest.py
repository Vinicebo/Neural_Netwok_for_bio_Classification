"""Phase 1b of audit_and_methods.md: cheap tests on top of prev20, the arm phase 1 confirmed.

PRIME, genus. Base: prev20 = raw counts of the 435 genera detected in >= 20 studies (a read in
>= 5% of a study's samples; phase1_forest.studies_detected). Every arm changes one thing against it:

    prev20_studyw     forest with sample weights so that, within each class, every training study
                      weighs the same (w = 1 / (samples of that study and class x studies of that
                      class)); class_weight off, since the weights already balance the classes (1.5)
    prev20_logreg     multinomial logistic regression on CLR (log(counts + 0.5) minus the sample
                      mean over the 435 genera), standardised; class_weight balanced, C = 1 (1.7)
    prev20_hgb        HistGradientBoostingClassifier on the counts, class_weight balanced,
                      scikit-learn defaults otherwise (1.7)
    prev20_multirank  prev20 plus phylum counts, filtered by the same >= 20 studies rule (1.8).
                      Order is cached but cloud-only in OneDrive (reading it hung); class and
                      family are not cached and were not downloaded
    prev20_depth1000  prev20 without samples of fewer than 1,000 reads, in training and scoring

Screen, rule and outputs as phase1_forest.py: proxy (10 fixed folds by study), seeds 0-2, each arm
paired with prev20 of the same seed on the samples both score. Goes to LOPO if mean delta balacc6
> +0.005 with 3 of 3 seeds higher, or mean delta balacc4 > +0.005 with 3 of 3 higher and mean delta
balacc6 >= -0.005. Study control on seed 0 with the arm's own model (none for prev20_studyw: the
weights are by body-site class, which the study control does not have; none in the screen for
prev20_hgb, whose 87-class fit takes hours on this machine, only if it goes to LOPO).
prev20's proxy must equal phase 1's prev20 proxy exactly. The logistic regression is deterministic,
so its 3 seeds give the same predictions; the paired differences still vary because prev20's do.

LOPO confirmation (--lopo ARM ...): seeds 0-4, prev20's LOPO and study control copied from
phase 1; confirm.csv with the rule of phase1_forest.confirm (against prev20).

Writes outputs/phase1b/. Run from bodysite_xproject/:
    python experiments/phase1b_forest.py --smoke
    python experiments/phase1b_forest.py
    python experiments/phase1b_forest.py --lopo ARM [ARM ...] [--no-control]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from eval_tools import PROXY_FOLDS, metrics, paired, proxy_folds  # noqa: E402
from exclude_low_quality import rank_config  # noqa: E402
from paper_methods import load_prime  # noqa: E402
from phase1_forest import common, studies_detected  # noqa: E402

BASE = "prev20"
ARMS = [BASE, "prev20_studyw", "prev20_logreg", "prev20_hgb", "prev20_multirank",
        "prev20_depth1000"]
K_STUDIES = 20
# order is cached but cloud-only in OneDrive (reading it hangs); class and family are not cached
RANKS = ("phylum",)
OUT = Path("outputs/phase1b")
P1 = Path("outputs/phase1")


def pred_path(arm, ev, seed):
    return OUT / "predictions" / f"{arm}_{ev}_s{seed}.csv.gz"


# ----------------------------------------------------------------------------- models
def model(arm, cfg):
    if arm == "prev20_logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000))
    if arm == "prev20_hgb":
        return HistGradientBoostingClassifier(class_weight="balanced",
                                              random_state=cfg["random_state"])
    if arm == "prev20_studyw":
        return RandomForestClassifier(**{**cfg["rf"], "class_weight": None})
    return RandomForestClassifier(**cfg["rf"])


def study_weights(y, groups):
    """Within each class, every study weighs the same; every class sums to 1."""
    d = pd.DataFrame({"y": y, "g": groups})
    n_sc = d.groupby(["y", "g"]).y.transform("size").values
    k_c = d.groupby("y").g.transform("nunique").values
    return 1.0 / (n_sc * k_c)


def fit_predict(arm, cfg, Xtr, ytr, gtr, Xte):
    m = model(arm, cfg)
    if arm == "prev20_studyw":
        m.fit(Xtr, ytr, sample_weight=study_weights(ytr, gtr))
    else:
        m.fit(Xtr, ytr)
    return m.predict(Xte)


def evaluate(arm, Z, m_ev, cfg, ev, fold, min_test):
    """Proxy (fixed 10 folds) or LOPO, scoring projects with >= min_test samples."""
    Xv, y, g = Z.values, m_ev.site_std.values, m_ev.project.values
    n = pd.Series(g).map(pd.Series(g).value_counts()).values
    scored = n >= min_test
    if ev == "proxy":
        f = pd.Series(g).map(fold).values
        splits = [((f == k) & scored, f != k) for k in range(PROXY_FOLDS)]
    else:
        splits = [(g == p, g != p) for p in np.unique(g[scored])]
    parts = []
    for te, tr in splits:
        if not te.any() or len(np.unique(y[tr])) < 2:
            continue
        pred = fit_predict(arm, cfg, Xv[tr], y[tr], g[tr], Xv[te])
        parts.append(pd.DataFrame({"sample_id": m_ev.sample_id.values[te], "project": g[te],
                                   "site_true": y[te], "site_pred": pred}))
    return pd.concat(parts, ignore_index=True)


def study_control(arm, Z, projects, cfg, min_samples=40):
    """validate.project_control with the arm's own model (identical for the forest)."""
    g = np.asarray(projects)
    big = pd.Series(g).value_counts()
    m = np.isin(g, big[big >= min_samples].index)
    X, y = Z.values[m], g[m]
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=cfg["random_state"]).split(X, y):
        pred[te] = model(arm, cfg).fit(X[tr], y[tr]).predict(X[te])
    return float(accuracy_score(y, pred)), int(m.sum())


# ----------------------------------------------------------------------------- inputs
def other_ranks(config, meta, smoke):
    """Phylum and order counts aligned to the genus samples, each filtered by >= K_STUDIES."""
    out = []
    for r in RANKS:
        Xr, mr = load_dataset(rank_config(config, r))
        Xr = Xr.set_axis(mr.sample_id.values).reindex(meta.sample_id.values).fillna(0)
        n = studies_detected(Xr, meta.project.values)
        keep = n.index[n >= (2 if smoke else K_STUDIES)]
        out.append(Xr[keep].add_prefix(f"{r}:").reset_index(drop=True))
        print(f"[p1b] {r}: {len(keep)} of {Xr.shape[1]} taxa kept", flush=True)
    return pd.concat(out, axis=1)


def features(arm, Xg, extra):
    c = Xg.values.astype(np.float32)
    if arm == "prev20_logreg":
        v = np.log(c + 0.5)
        return pd.DataFrame(v - v.mean(axis=1, keepdims=True), columns=Xg.columns)
    if arm == "prev20_multirank":
        return pd.concat([pd.DataFrame(c, columns=Xg.columns),
                          extra.astype(np.float32)], axis=1)
    return pd.DataFrame(c, columns=Xg.columns)


# ----------------------------------------------------------------------------- summary
def deltas(arm, ev, sds):
    pa, pb, d6, d4 = [], [], [], []
    for s in sds:
        a, b = common(pd.read_csv(pred_path(arm, ev, s)), pd.read_csv(pred_path(BASE, ev, s)))
        ma, mb = metrics(a), metrics(b)
        d6.append(ma["balacc6"] - mb["balacc6"])
        d4.append(ma["balacc4"] - mb["balacc4"])
        pa.append(a)
        pb.append(b)
    return pa, pb, d6, d4


def summarise(seeds):
    done = load_checkpoint(OUT / "checkpoint.jsonl")
    runs = pd.DataFrame([r["row"] for r in done.values()])
    if runs.empty:
        return
    runs = runs.sort_values(["eval", "arm", "seed"])
    runs.to_csv(OUT / "runs.csv", index=False)
    p1 = load_checkpoint(P1 / "checkpoint.jsonl")
    rep = [{"seed": s, "phase1b": float(r.balacc6), "phase1": p1[f"{BASE}|proxy|{s}"]["row"]["balacc6"]}
           for s in seeds for r in runs[(runs.arm == BASE) & (runs["eval"] == "proxy")
                                        & (runs.seed == s)].itertuples()
           if f"{BASE}|proxy|{s}" in p1]
    rep = pd.DataFrame(rep)
    if not rep.empty:
        rep["same"] = (rep.phase1b - rep.phase1).abs() < 1e-9
    rep.to_csv(OUT / "reproduction.csv", index=False)

    ct = runs[runs["eval"] == "control"].set_index(["arm", "seed"]).accuracy
    for ev in ("proxy", "lopo"):
        r_ev = runs[runs["eval"] == ev]
        want = list(seeds) if ev == "proxy" else list(range(5))
        rows = []
        for arm in ARMS[1:]:
            sds = [s for s in want if pred_path(arm, ev, s).exists()
                   and pred_path(BASE, ev, s).exists()
                   and not r_ev[(r_ev.arm == arm) & (r_ev.seed == s)].empty]
            if not sds:
                continue
            pa, pb, d6, d4 = deltas(arm, ev, sds)
            pr = paired(pa, pb)
            m6, m4 = float(np.mean(d6)), float(np.mean(d4))
            n6, n4 = int(sum(x > 0 for x in d6)), int(sum(x > 0 for x in d4))
            cs = [s for s in want if (arm, s) in ct.index and (BASE, s) in ct.index]
            dc = [float(ct[(arm, s)] - ct[(BASE, s)]) for s in cs]
            mc = float(np.mean(dc)) if dc else float("nan")
            nc = int(sum(x < 0 for x in dc))
            full = len(sds) == len(want)
            if ev == "proxy":
                verdict = full and ((m6 > 0.005 and n6 == len(sds)) or
                                    (m4 > 0.005 and n4 == len(sds) and m6 >= -0.005))
            else:
                favour = pr["per_study"]["n_better"] > pr["per_study"]["n_worse"]
                if not full:
                    verdict = "incomplete"
                elif ((n6 >= 4 and m6 > 0.005) or
                      (len(cs) == 5 and nc >= 4 and mc < -0.005 and m6 >= -0.005)) and favour:
                    verdict = "helps"
                elif sum(x < 0 for x in d6) >= 4 and m6 < -0.005:
                    verdict = "worse"
                else:
                    verdict = "no clear effect"
            ra = r_ev[(r_ev.arm == arm) & r_ev.seed.isin(sds)]
            rows.append({
                "arm": arm, "n_seeds": len(sds), "n_features": int(ra.n_features.iloc[0]),
                "n_scored_common": len(pa[0]), "n_projects_common": int(pa[0].project.nunique()),
                "balacc6": round(float(ra.balacc6.mean()), 4),
                "delta_balacc6": round(m6, 4), "seeds_higher6": n6,
                "delta_balacc4": round(m4, 4), "seeds_higher4": n4,
                "boot6_low": pr["balacc6"]["ci_low"], "boot6_high": pr["balacc6"]["ci_high"],
                "boot4_low": pr["balacc4"]["ci_low"], "boot4_high": pr["balacc4"]["ci_high"],
                "studies_better": pr["per_study"]["n_better"],
                "studies_worse": pr["per_study"]["n_worse"],
                "wilcoxon_p": pr["per_study"]["wilcoxon_p"],
                "recall_Nasal": round(float(ra.recall_Nasal.mean()), 4),
                "recall_LowerAirway": round(float(ra.recall_LowerAirway.mean()), 4),
                "recall_Urogenital": round(float(ra.recall_Urogenital.mean()), 4),
                "delta_study_control": round(mc, 4) if dc else None,
                "n_control_seeds": len(cs), "seeds_control_lower": nc,
                ("goes_to_lopo" if ev == "proxy" else "verdict"): verdict})
        if rows:
            out = pd.DataFrame(rows)
            out.to_csv(OUT / ("screen.csv" if ev == "proxy" else "confirm.csv"), index=False)
            print(out.to_string(index=False))
            if ev == "proxy":
                (OUT / "screen.json").write_text(json.dumps(
                    {"seeds": list(seeds), "base": BASE,
                     "go_to_lopo": out[out.goes_to_lopo == True].arm.tolist()},  # noqa: E712
                    indent=2))


def import_phase1(ckpt, done):
    """prev20's LOPO predictions and study control, seeds 0-4, from phase 1."""
    p1 = load_checkpoint(P1 / "checkpoint.jsonl")
    for s in range(5):
        for ev in ("lopo", "control"):
            key = f"{BASE}|{ev}|{s}"
            if key in done or key not in p1:
                continue
            if ev == "lopo":
                src = P1 / "predictions" / f"{BASE}_lopo_s{s}.csv.gz"
                if not src.exists():
                    continue
                pred_path(BASE, ev, s).write_bytes(src.read_bytes())
            row = {**p1[key]["row"], "source": "phase1"}
            append_checkpoint(ckpt, {"key": key, "row": row})
            done[key] = {"row": row}
            print(f"[p1b] {key} copied from phase 1", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--lopo", nargs="+", default=None)
    ap.add_argument("--no-control", action="store_true",
                    help="with --lopo: LOPO only; the study control is run later by rerunning without it")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    global OUT
    if args.smoke:
        OUT = OUT / "smoke"
        args.seeds = [0]
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    if args.summarise_only:
        summarise(args.seeds)
        return

    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("phase 1b runs on the pipeline default (max_unassigned_fraction: null)")
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
    X, meta, ev, depth, _, cfg = load_prime(argparse.Namespace(smoke=args.smoke), config)
    n_st = studies_detected(X, meta.project.values)
    keep = n_st.index[n_st >= (2 if args.smoke else K_STUDIES)]
    meta_ev = meta[ev].reset_index(drop=True)
    Xg = X.loc[ev, keep].reset_index(drop=True)
    depth_ev = depth[ev]
    extra = None
    if "prev20_multirank" in (args.lopo or args.arms):
        extra = other_ranks(config, meta, args.smoke).loc[ev].reset_index(drop=True)
    fold = proxy_folds(meta_ev, cfg)
    min_test = cfg.get("min_test_samples", 25)
    print(f"[p1b] scoring {len(meta_ev)} samples, {meta_ev.project.nunique()} projects, "
          f"{len(keep)} genera", flush=True)

    ckpt = OUT / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    if args.lopo:
        if not args.smoke:
            import_phase1(ckpt, done)
        arms = [BASE] + [a for a in args.lopo if a != BASE]
        jobs = [(a, e, s) for a in arms for s in ([0] if args.smoke else range(5))
                for e in ("lopo", "control")]
    else:
        jobs = [(a, "proxy", s) for a in args.arms for s in args.seeds] + \
               [(a, "control", args.seeds[0]) for a in args.arms]
    # no study control for studyw (weights are by body-site class) nor in the screen for hgb (one
    # tree per study and iteration: 87 x 100 per fold, hours on this machine)
    jobs = [j for j in jobs if not (j[1] == "control" and (
        j[0] == "prev20_studyw" or (j[0] == "prev20_hgb" and not args.lopo) or args.no_control))]
    keep_awake(True)
    try:
        for arm in dict.fromkeys(j[0] for j in jobs):
            todo = [j for j in jobs if j[0] == arm and f"{j[0]}|{j[1]}|{j[2]}" not in done]
            if not todo:
                continue
            Z, m_ev = features(arm, Xg, extra), meta_ev
            if arm == "prev20_depth1000":
                k = depth_ev >= 1000
                Z, m_ev = Z[k].reset_index(drop=True), meta_ev[k].reset_index(drop=True)
            for _, e, seed in todo:
                t0 = time.time()
                c_seed = seeded(cfg, seed)
                if e == "control":
                    acc, n = study_control(arm, Z, m_ev.project.values, c_seed)
                    row = {"arm": arm, "eval": e, "seed": seed, "n_features": Z.shape[1],
                           "accuracy": round(acc, 4), "n_samples": n}
                else:
                    pred = evaluate(arm, Z, m_ev, c_seed, e, fold, min_test)
                    pred.to_csv(pred_path(arm, e, seed), index=False)
                    row = {"arm": arm, "eval": e, "seed": seed, "n_features": Z.shape[1],
                           **metrics(pred)}
                row["seconds"] = round(time.time() - t0, 1)
                append_checkpoint(ckpt, {"key": f"{arm}|{e}|{seed}", "row": row})
                show = row.get("balacc6", row.get("accuracy"))
                print(f"[p1b] {arm} {e} s{seed}: {show:.4f} ({row['seconds']:.0f}s)", flush=True)
            del Z
    finally:
        keep_awake(False)
    summarise(args.seeds)


if __name__ == "__main__":
    main()
