"""Phase 1 of audit_and_methods.md: cheap tests on the forest, screened with the proxy.

PRIME, genus, the round 5 forest (config rf, balanced class weights). Every arm changes one thing
against A (raw counts, all genera, all samples):

    depth1000, depth5000    samples with fewer reads removed, from training and from scoring (1.1)
    relative                counts / depth (1.2)
    log_cp10k               log1p(counts / depth * 1e4) (1.2)
    clr                     log(counts + 0.5) minus the sample's mean over genera (1.2)
    presence                1 where the genus has a read, else 0 (1.2)
    prev5, prev10, prev20   raw counts, only genera detected in >= k studies (1.3). A genus is
                            detected in a study when it has a read in >= 5% of that study's samples.
                            Counted on all 52,826 samples and 111 studies, with no labels
                            (transductive, like the autoencoder pre-training).

    abund_genus             raw counts, only genera whose mean relative abundance over all 52,826
                            samples is >= 0.01% (1.4, first reading of Gail's cutoff; no labels)
    abund_entry             raw counts with each sample's entries under 0.01% of its depth set to 0
                            (1.4, second reading). A sample with < 10,000 reads loses nothing.

The two readings of the 0.01% cutoff were added on 21/11, after the first screen; same rule.

Screen: eval_tools.proxy_predictions (10 fixed folds by study, accepted in phase 0), seeds 0-2.
The fold of every project is computed once from the unfiltered design, so the depth floor never
moves a project. Each arm is compared with A of the same seed on the samples both arms score (the
depth floor removes samples, and a project that falls below 25 samples stops being scored).

Rule fixed before running. An arm goes on to LOPO with 5 seeds if, against A:
    mean delta balacc6 > +0.005 with balacc6 higher in 3 of 3 seeds; or
    mean delta balacc4 > +0.005 with balacc4 higher in 3 of 3 seeds, and mean delta balacc6 >= -0.005.
Otherwise it is screened out. Also reported, not used in the rule: a paired bootstrap over studies
and the per-study comparison (eval_tools.paired), and the study control (validate.project_control,
seed 0 only in the screen).

A of the proxy must equal phase 0's A proxy (outputs/phase0/checkpoint.jsonl) exactly.

Writes outputs/phase1/: predictions/, checkpoint.jsonl, runs.csv, screen.csv, screen.json,
reproduction.csv, prevalence.csv, run.log; with --lopo also confirm.csv (rule in `confirm`), with
the study control on seeds 0-4. A's LOPO predictions are copied from phase 0, not rerun.

Run from bodysite_xproject/:
    python experiments/phase1_forest.py --smoke
    python experiments/phase1_forest.py
    python experiments/phase1_forest.py --summarise-only
    python experiments/phase1_forest.py --lopo ARM [ARM ...]      # confirmation, seeds 0-4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from validate import project_control  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from eval_tools import (lopo_predictions, metrics, paired, proxy_folds,  # noqa: E402
                        proxy_predictions)
from paper_methods import load_prime  # noqa: E402

ARMS = ["A", "depth1000", "depth5000", "relative", "log_cp10k", "clr", "presence",
        "prev5", "prev10", "prev20", "abund_genus", "abund_entry"]
ABUND = 1e-4
DEPTH = {"depth1000": 1000, "depth5000": 5000}
PREV = {"prev5": 5, "prev10": 10, "prev20": 20}
DETECT_FRACTION = 0.05
OUT = Path("outputs/phase1")


def pred_path(arm, ev, seed):
    return OUT / "predictions" / f"{arm}_{ev}_s{seed}.csv.gz"


def studies_detected(X, projects):
    """Number of studies in which each genus has a read in >= DETECT_FRACTION of the samples."""
    projects = np.asarray(projects)
    v = X.values
    n = np.zeros(X.shape[1], dtype=int)
    for p in np.unique(projects):
        n += (v[projects == p] > 0).mean(axis=0) >= DETECT_FRACTION
    return pd.Series(n, index=X.columns)


def features(arm, Xe, n_studies, mean_rel=None):
    """Input of one arm, on the scored design rows only (float32)."""
    c = Xe.values.astype(np.float32)
    if arm == "abund_genus":
        keep = mean_rel.index[mean_rel >= ABUND]
        return pd.DataFrame(Xe[keep].values.astype(np.float32), columns=keep)
    if arm == "abund_entry":
        v = c.copy()
        v[c < ABUND * c.sum(axis=1, keepdims=True)] = 0
        return pd.DataFrame(v, columns=Xe.columns)
    if arm in ("A",) or arm in DEPTH:
        return pd.DataFrame(c, columns=Xe.columns)
    if arm in PREV:
        keep = n_studies.index[n_studies >= PREV[arm]]
        return pd.DataFrame(Xe[keep].values.astype(np.float32), columns=keep)
    depth = c.sum(axis=1, keepdims=True)
    if arm == "relative":
        v = c / depth
    elif arm == "log_cp10k":
        v = np.log1p(c / depth * 1e4)
    elif arm == "clr":
        v = np.log(c + 0.5)
        v -= v.mean(axis=1, keepdims=True)
    elif arm == "presence":
        v = (c > 0).astype(np.float32)
    else:
        raise ValueError(arm)
    return pd.DataFrame(v.astype(np.float32), columns=Xe.columns)


def common(a, b):
    """Restrict two prediction tables to the samples both score."""
    ids = set(a.sample_id) & set(b.sample_id)
    return a[a.sample_id.isin(ids)].reset_index(drop=True), b[b.sample_id.isin(ids)].reset_index(drop=True)


def confirm(runs):
    """LOPO confirmation, seeds 0-4, against A on the samples both arms score (confirm.csv).
    Rule (round 7, plus the per-study check of audit_and_methods.md, fixed before running):
      helps: LOPO higher in >= 4 of 5 seeds with mean delta > 0.005, or study control lower in
             >= 4 of 5 with mean delta < -0.005 and mean LOPO delta >= -0.005; and in both cases
             more held-out studies better than worse;
      worse: LOPO lower in >= 4 of 5 with mean delta < -0.005;
      otherwise no clear effect."""
    lo, ct = runs[runs["eval"] == "lopo"], runs[runs["eval"] == "control"]
    rows = []
    for arm in [a for a in ARMS if a != "A"]:
        sds = [s for s in range(5) if not lo[(lo.arm == arm) & (lo.seed == s)].empty
               and pred_path(arm, "lopo", s).exists() and pred_path("A", "lopo", s).exists()]
        if not sds:
            continue
        pa, pb, d6, d4 = [], [], [], []
        for s in sds:
            a, b = common(pd.read_csv(pred_path(arm, "lopo", s)), pd.read_csv(pred_path("A", "lopo", s)))
            ma, mb = metrics(a), metrics(b)
            d6.append(ma["balacc6"] - mb["balacc6"])
            d4.append(ma["balacc4"] - mb["balacc4"])
            pa.append(a)
            pb.append(b)
        pr = paired(pa, pb)
        ca = ct[ct.arm == arm].set_index("seed").accuracy
        cb = ct[ct.arm == "A"].set_index("seed").accuracy
        cs = sorted(set(ca.index) & set(cb.index) & set(range(5)))
        dc = [float(ca[s] - cb[s]) for s in cs]
        m6, mc = float(np.mean(d6)), (float(np.mean(dc)) if dc else float("nan"))
        n6, nc = int(sum(x > 0 for x in d6)), int(sum(x < 0 for x in dc))
        studies_favour = pr["per_study"]["n_better"] > pr["per_study"]["n_worse"]
        if len(sds) < 5 or len(cs) < 5:
            verdict = "incomplete"
        elif ((n6 >= 4 and m6 > 0.005) or (nc >= 4 and mc < -0.005 and m6 >= -0.005)) \
                and studies_favour:
            verdict = "helps"
        elif sum(x < 0 for x in d6) >= 4 and m6 < -0.005:
            verdict = "worse"
        else:
            verdict = "no clear effect"
        ra = lo[(lo.arm == arm) & lo.seed.isin(sds)]
        rows.append({
            "arm": arm, "n_seeds": len(sds), "n_features": int(ra.n_features.iloc[0]),
            "n_scored_common": len(pa[0]), "n_projects_common": int(pa[0].project.nunique()),
            "balacc6": round(float(ra.balacc6.mean()), 4),
            "delta_balacc6": round(m6, 4), "seeds_higher6": n6,
            "delta_balacc4": round(float(np.mean(d4)), 4), "seeds_higher4": int(sum(x > 0 for x in d4)),
            "boot6_low": pr["balacc6"]["ci_low"], "boot6_high": pr["balacc6"]["ci_high"],
            "boot4_low": pr["balacc4"]["ci_low"], "boot4_high": pr["balacc4"]["ci_high"],
            "studies_better": pr["per_study"]["n_better"], "studies_worse": pr["per_study"]["n_worse"],
            "wilcoxon_p": pr["per_study"]["wilcoxon_p"],
            "recall_Nasal": round(float(ra.recall_Nasal.mean()), 4),
            "recall_LowerAirway": round(float(ra.recall_LowerAirway.mean()), 4),
            "study_control": round(float(ca[cs].mean()), 4) if cs else None,
            "delta_study_control": round(mc, 4), "seeds_control_lower": nc, "n_control_seeds": len(cs),
            "verdict": verdict})
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(OUT / "confirm.csv", index=False)
        print(out.to_string(index=False))


def import_phase0_lopo(ckpt, done):
    """A's LOPO predictions for seeds 0-4 already exist from phase 0 (same data, forest and seeds;
    phase 1's A proxy equals phase 0's exactly). Copy them instead of rerunning."""
    p0 = load_checkpoint(Path("outputs/phase0/checkpoint.jsonl"))
    for s in range(5):
        key, src = f"A|lopo|{s}", Path("outputs/phase0/predictions") / f"A_lopo_s{s}.csv.gz"
        if key in done or f"A|lopo|{s}" not in p0 or not src.exists():
            continue
        pred_path("A", "lopo", s).write_bytes(src.read_bytes())
        r = dict(p0[key]["row"])
        row = {"arm": "A", "eval": "lopo", "seed": s, "source": "phase0",
               **{k: v for k, v in r.items() if k not in ("cond", "eval", "seed", "train_seconds")}}
        append_checkpoint(ckpt, {"key": key, "row": row})
        done[key] = {"row": row}
        print(f"[p1] A lopo s{s}: {row['balacc6']:.4f} (from phase 0)", flush=True)


def summarise(seeds):
    done = load_checkpoint(OUT / "checkpoint.jsonl")
    runs = pd.DataFrame([r["row"] for r in done.values()])
    if runs.empty:
        return
    runs = runs.sort_values(["eval", "arm", "seed"])
    runs.to_csv(OUT / "runs.csv", index=False)

    # reproduction of phase 0's A proxy
    p0 = load_checkpoint(Path("outputs/phase0/checkpoint.jsonl"))
    rep = []
    for sd in seeds:
        k = f"A|proxy|{sd}"
        mine = runs[(runs.arm == "A") & (runs["eval"] == "proxy") & (runs.seed == sd)]
        if k in p0 and not mine.empty:
            a, b = mine.balacc6.iloc[0], p0[k]["row"]["balacc6"]
            rep.append({"seed": sd, "phase1": a, "phase0": b, "same": abs(a - b) < 1e-9})
    pd.DataFrame(rep).to_csv(OUT / "reproduction.csv", index=False)

    confirm(runs)
    rows = []
    for ev in ("proxy",):
        r_ev = runs[runs["eval"] == ev]
        for arm in [a for a in ARMS if a != "A"]:
            sds = sorted(set(r_ev[r_ev.arm == arm].seed) & set(r_ev[r_ev.arm == "A"].seed)
                         & set(seeds if ev == "proxy" else range(5)))
            sds = [s for s in sds if pred_path(arm, ev, s).exists() and pred_path("A", ev, s).exists()]
            if not sds:
                continue
            pa, pb, d6, d4 = [], [], [], []
            for s in sds:
                a, b = common(pd.read_csv(pred_path(arm, ev, s)), pd.read_csv(pred_path("A", ev, s)))
                ma, mb = metrics(a), metrics(b)
                d6.append(ma["balacc6"] - mb["balacc6"])
                d4.append(ma["balacc4"] - mb["balacc4"])
                pa.append(a)
                pb.append(b)
            pr = paired(pa, pb)
            m6, m4 = float(np.mean(d6)), float(np.mean(d4))
            n6, n4 = int(sum(x > 0 for x in d6)), int(sum(x > 0 for x in d4))
            full = len(sds) == (len(seeds) if ev == "proxy" else 5)
            passes = full and ((m6 > 0.005 and n6 == len(sds)) or
                               (m4 > 0.005 and n4 == len(sds) and m6 >= -0.005))
            ra = r_ev[(r_ev.arm == arm) & r_ev.seed.isin(sds)]
            sc = runs[(runs.arm == arm) & (runs["eval"] == "control") & (runs.seed == seeds[0])]
            sc0 = runs[(runs.arm == "A") & (runs["eval"] == "control") & (runs.seed == seeds[0])]
            rows.append({
                "eval": ev, "arm": arm, "n_seeds": len(sds), "n_features": int(ra.n_features.iloc[0]),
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
                "study_control_s0": (round(float(sc.accuracy.iloc[0]), 4) if not sc.empty else None),
                "delta_study_control_s0": (round(float(sc.accuracy.iloc[0] - sc0.accuracy.iloc[0]), 4)
                                           if not sc.empty and not sc0.empty else None),
                "goes_to_lopo": passes})
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT / "screen.csv", index=False)
    if not sc.empty:
        px = sc[sc["eval"] == "proxy"]
        verdict = {"seeds": seeds, "arms_screened": px.arm.tolist(),
                   "go_to_lopo": px[px.goes_to_lopo == True].arm.tolist()}  # noqa: E712
        (OUT / "screen.json").write_text(json.dumps(verdict, indent=2))
        print(sc.to_string(index=False))
        print(json.dumps(verdict, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--lopo", nargs="+", default=None, help="arms to confirm with LOPO, seeds 0-4")
    ap.add_argument("--smoke", action="store_true", help="few projects, 20 trees, seed 0")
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
        raise SystemExit("phase 1 runs on the pipeline default (max_unassigned_fraction: null)")
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
    X, meta, ev, depth, _, cfg = load_prime(argparse.Namespace(smoke=args.smoke), config)
    meta_ev = meta[ev].reset_index(drop=True)
    depth_ev = depth[ev]
    Xe = X[ev].reset_index(drop=True)
    fold = proxy_folds(meta_ev, cfg)
    n_studies = studies_detected(X, meta.project.values)
    n_studies.rename("studies_detected").rename_axis("genus").to_csv(OUT / "prevalence.csv")
    tot = np.zeros(X.shape[1])
    for i in range(0, len(X), 5000):  # in chunks: a float64 copy of X is about 2 GB
        v = X.values[i:i + 5000].astype(np.float64)
        tot += (v / v.sum(axis=1, keepdims=True)).sum(axis=0)
    mean_rel = pd.Series(tot / len(X), index=X.columns)
    mean_rel.rename("mean_relative_abundance").rename_axis("genus").to_csv(OUT / "abundance.csv")
    ce = Xe.values
    print(f"[p1] abund_genus keeps {int((mean_rel >= ABUND).sum())} genera; abund_entry zeroes "
          f"{int(((ce > 0) & (ce < ABUND * ce.sum(axis=1, keepdims=True))).sum())} of "
          f"{int((ce > 0).sum())} non-zero entries", flush=True)
    print(f"[p1] scoring {len(meta_ev)} samples, {meta_ev.project.nunique()} projects; genera kept "
          f"by prevalence: " + ", ".join(f"{a} {int((n_studies >= k).sum())}"
                                         for a, k in PREV.items()), flush=True)
    for a, f in DEPTH.items():
        print(f"[p1] {a}: removes {int((depth_ev < f).sum())} scored-design samples", flush=True)

    ckpt = OUT / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    if args.lopo:
        if not args.smoke:
            import_phase0_lopo(ckpt, done)
        arms = ["A"] + [x for x in args.lopo if x != "A"]
        seeds5 = [0] if args.smoke else range(5)
        jobs = [(a, e, s) for a in arms for s in seeds5 for e in ("lopo", "control")]
    else:
        jobs = [(a, "proxy", s) for a in args.arms for s in args.seeds] + \
               [(a, "control", args.seeds[0]) for a in args.arms]
    keep_awake(True)
    try:
        for arm in dict.fromkeys(j[0] for j in jobs):
            todo = [j for j in jobs if j[0] == arm and f"{j[0]}|{j[1]}|{j[2]}" not in done]
            if not todo:
                continue
            Z, m_ev = features(arm, Xe, n_studies, mean_rel), meta_ev
            if arm in DEPTH:
                k = depth_ev >= DEPTH[arm]
                Z, m_ev = Z[k].reset_index(drop=True), meta_ev[k].reset_index(drop=True)
            for _, e, seed in todo:
                t0 = time.time()
                c_seed = seeded(cfg, seed)
                if e == "control":
                    r = project_control(Z, m_ev.project.values, c_seed)
                    row = {"arm": arm, "eval": e, "seed": seed, "n_features": Z.shape[1],
                           "accuracy": round(r.get("accuracy", float("nan")), 4),
                           "n_projects": r.get("n_projects"), "n_samples": len(m_ev)}
                else:
                    pred = (lopo_predictions(Z, m_ev, c_seed)[1] if e == "lopo"
                            else proxy_predictions(Z, m_ev, c_seed, fold))
                    pred.to_csv(pred_path(arm, e, seed), index=False)
                    row = {"arm": arm, "eval": e, "seed": seed, "n_features": Z.shape[1],
                           **metrics(pred)}
                row["seconds"] = round(time.time() - t0, 1)
                append_checkpoint(ckpt, {"key": f"{arm}|{e}|{seed}", "row": row})
                show = row.get("balacc6", row.get("accuracy"))
                print(f"[p1] {arm} {e} s{seed}: {show:.4f} ({row['seconds']:.0f}s)", flush=True)
            del Z
    finally:
        keep_awake(False)
    summarise(args.seeds)


if __name__ == "__main__":
    main()
