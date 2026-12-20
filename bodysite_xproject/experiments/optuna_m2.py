"""Hyperparameter search for the study-conditioned autoencoder (M2) with Optuna (round 5, Task 6).

The rule: the search never looks at the LOPO score it will be judged on. So:

1. The 96 modelled studies are split ONCE (seed 42) into ~30% TUNING and ~70% EVALUATION
   studies, stratified by each study's dominant body site, with at least one tuning study per
   body site and >= min_projects_per_site evaluation studies per body site. The split is
   written to outputs_optuna/study_split.csv before the first trial.
2. Each trial trains M2 on the samples of the tuning studies only and scores its latent on the
   tuning studies only, with a light internal validation (random forest, 100 trees):
     objective 1, maximise: body-site balanced accuracy, GroupKFold(5) by study
     objective 2, minimise: study-identification accuracy (validate.project_control: 3-fold,
                            studies with >= 40 samples)
3. Sampler: GPSampler (Gaussian-process Bayesian optimisation, multi-objective since Optuna
   4.4), 10 random start-up trials, seed 42. Not NSGA-II or default TPE: each trial is
   expensive and the budget is a few dozen trials. No pruning (Optuna's pruners do not
   support multi-objective studies, and the cost is in the evaluation, not the epochs). The
   study is stored in SQLite and resumes. --sampler botorch runs the same search with
   optuna-integration's BoTorchSampler as a separate study.
4. --final: three points of the Pareto front (best body site, lowest study accuracy, knee =
   closest to the ideal point after scaling both objectives to [0, 1]) are retrained on every
   sample (as the standard M2) and evaluated ONCE with the full LOPO / mixed / study control
   on the evaluation studies only, next to the standard M2, M0 and raw genus on the same
   studies (seed 42 throughout, as in round 4). The results are checkpointed, so rerunning
   --final reads them back instead of evaluating again.

Pre-training stays transductive in the final evaluation (counts and study ids of the held-out
studies are seen, never their body-site labels), as for every autoencoder here.

Outputs (outputs_optuna/): study_split.csv, optuna.db, trials.csv, pareto.csv,
final_eval.csv, final_checkpoint.jsonl, run_info.json; figure outputs/round5/fig_optuna_pareto.png

Run from bodysite_xproject/:
    python experiments/optuna_m2.py --config config.yaml --trials 36
    python experiments/optuna_m2.py --config config.yaml --final
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import pandas as pd
import psutil
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design, project_control  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint, run_condition  # noqa: E402
from abundance_by_body_site import academic_style  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from exclude_low_quality import MIN_ROWS, rank_config  # noqa: E402

TUNE_FRACTION = 0.30
SPLIT_SEED = 42
STUDY_NAME = {"gp": "m2_gp", "botorch": "m2_botorch"}
BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#777777"


# ------------------------------------------------------------------------- data
def load(config):
    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS["genus"]:
        raise SystemExit(f"[optuna] only {len(X)} genus samples -- cache looks truncated")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    return X, meta, eligible


def make_split(meta, eligible, min_projects, out):
    """Studies -> tuning / evaluation, stratified by dominant body site."""
    path = out / "study_split.csv"
    if path.exists():
        return pd.read_csv(path)
    lab = meta[meta.site_std.isin(eligible)]
    dom = lab.groupby("project").site_std.agg(lambda s: s.value_counts().index[0])
    sites = lab.groupby("project").site_std.agg(lambda s: "|".join(sorted(s.unique())))
    rng = np.random.default_rng(SPLIT_SEED)
    for attempt in range(1000):
        tune = []
        for site, studies in dom.groupby(dom).groups.items():
            studies = sorted(studies)
            k = max(1, int(round(TUNE_FRACTION * len(studies))))
            tune += list(rng.choice(studies, size=k, replace=False))
        ev = lab[~lab.project.isin(tune)].groupby("site_std").project.nunique()
        tu = lab[lab.project.isin(tune)].groupby("site_std").project.nunique()
        if (ev.reindex(eligible).fillna(0) >= min_projects).all() and \
                (tu.reindex(eligible).fillna(0) >= 1).all():
            break
    else:
        raise SystemExit("no split satisfies the per-site constraints")
    split = pd.DataFrame({"project": dom.index, "dominant_site": dom.values,
                          "sites": sites.loc[dom.index].values,
                          "n_labelled": lab.groupby("project").size().loc[dom.index].values})
    split["role"] = np.where(split.project.isin(tune), "tuning", "evaluation")
    split["split_attempt"] = attempt
    split.to_csv(path, index=False)
    return split


# ------------------------------------------------------------------------- objectives
def light_rf(seed=42):
    return RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1,
                                  random_state=seed)


def inner_scores(Z, y, groups, config):
    """Both objectives on the tuning studies."""
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(Z, y, groups):
        pred[te] = light_rf().fit(Z[tr], y[tr]).predict(Z[te])
    site_bacc = balanced_accuracy_score(y, pred)
    light = copy.deepcopy(config)
    light["rf"] = {**light["rf"], "n_estimators": 100}
    ctrl = project_control(pd.DataFrame(Z), groups, light)
    return float(site_bacc), float(ctrl["accuracy"])


def suggest(trial):
    return {**DEFAULT, "variant": "M2",
            "latent": trial.suggest_int("latent", 8, 128, log=True),
            "h1": trial.suggest_categorical("h1", [256, 512, 1024]),
            "h2": trial.suggest_categorical("h2", [64, 128, 256]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "epochs": trial.suggest_int("epochs", 20, 100, step=10),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "batch": trial.suggest_categorical("batch", [256, 512, 1024]),
            "transform": trial.suggest_categorical("transform", ["log1p_cp10k",
                                                                 "log1p_cp10k_standardised",
                                                                 "relative"])}


def fit_latent(X, meta, c, seed, lab_mask):
    """Train M2 on the given samples and return the latent of the labelled ones."""
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    x = torch.from_numpy(transform(X, c["transform"]))
    s = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    log = []
    model, secs, _ = train(x, s, len(studies), c, seed, log, verbose=False)
    z = model.encode(x).numpy()[lab_mask]
    return z, secs, log[-1]["recon_mse"]


# ------------------------------------------------------------------------- search
def run_search(args, config, X, meta, eligible, split, out):
    tune_ids = set(split.project[split.role == "tuning"])
    m = meta.project.isin(tune_ids).values
    Xt, mt = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    lab = mt.site_std.isin(eligible).values
    y, groups = mt.site_std.values[lab], mt.project.values[lab]
    print(f"[optuna] tuning: {len(tune_ids)} studies, {len(mt)} samples for training, "
          f"{int(lab.sum())} labelled for the objectives")

    if args.sampler == "gp":
        sampler = optuna.samplers.GPSampler(n_startup_trials=10, seed=42)
    else:
        from optuna_integration import BoTorchSampler
        sampler = BoTorchSampler(n_startup_trials=10, seed=42)
    study = optuna.create_study(study_name=STUDY_NAME[args.sampler], sampler=sampler,
                                directions=["maximize", "minimize"],
                                storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
                                load_if_exists=True)
    for k, v in {"tuning_studies": len(tune_ids), "tuning_samples": len(mt),
                 "objectives": "max body-site balanced acc (GroupKFold 5), "
                               "min study acc (project_control, RF 100)"}.items():
        study.set_user_attr(k, v)

    def objective(trial):
        c = suggest(trial)
        t0 = time.time()
        z, secs, mse = fit_latent(Xt, mt, c, 42, lab)
        site_bacc, study_acc = inner_scores(z, y, groups, config)
        trial.set_user_attr("train_seconds", secs)
        trial.set_user_attr("total_seconds", round(time.time() - t0, 1))
        trial.set_user_attr("final_recon_mse", round(mse, 5))
        print(f"[optuna] trial {trial.number}: site bacc {site_bacc:.4f}, study acc "
              f"{study_acc:.4f} ({time.time() - t0:.0f}s) {trial.params}")
        return site_bacc, study_acc

    n_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, args.trials - n_done)
    print(f"[optuna] {n_done} trials done, running {remaining} more")
    t0 = time.time()
    keep_awake(True)
    try:
        if remaining:
            study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    finally:
        keep_awake(False)
    write_trials(study, out, args.sampler, time.time() - t0)
    return study


def write_trials(study, out, sampler, seconds):
    rows = []
    pareto_ids = {t.number for t in study.best_trials}
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append({"sampler": sampler, "trial": t.number, "site_bacc": t.values[0],
                     "study_acc": t.values[1], "pareto": t.number in pareto_ids, **t.params,
                     **t.user_attrs})
    df = pd.DataFrame(rows)
    path = out / "trials.csv"
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old.sampler != sampler], df], ignore_index=True)
    df.to_csv(path, index=False)
    df[df.pareto].to_csv(out / "pareto.csv", index=False)
    info_path = out / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    d = df[df.sampler == sampler]
    info[sampler] = {"n_trials": int(len(d)), "n_pareto": int(d.pareto.sum()),
                     "trial_minutes_total": round(float(d.total_seconds.sum()) / 60, 1),
                     "trial_minutes_median": round(float(d.total_seconds.median()) / 60, 1),
                     "last_session_minutes": round(seconds / 60, 1),
                     "optuna_version": optuna.__version__}
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[optuna] {len(d)} trials, {int(d.pareto.sum())} on the Pareto front -> {path}")


# ------------------------------------------------------------------------- final
def pick_pareto(pareto):
    p = pareto.copy()
    a = (p.site_bacc - p.site_bacc.min()) / max(p.site_bacc.max() - p.site_bacc.min(), 1e-12)
    b = (p.study_acc.max() - p.study_acc) / max(p.study_acc.max() - p.study_acc.min(), 1e-12)
    p["dist_to_ideal"] = np.sqrt((1 - a) ** 2 + (1 - b) ** 2)
    picks = {"pareto_best_site": int(p.loc[p.site_bacc.idxmax(), "trial"]),
             "pareto_lowest_study": int(p.loc[p.study_acc.idxmin(), "trial"]),
             "pareto_knee": int(p.loc[p.dist_to_ideal.idxmin(), "trial"])}
    return picks


def run_final(args, config, X, meta, eligible, split, out):
    trials = pd.read_csv(out / "trials.csv")
    pareto = trials[(trials.sampler == args.sampler) & trials.pareto]
    picks = pick_pareto(pareto)
    ev_ids = set(split.project[split.role == "evaluation"])
    lab = meta.site_std.isin(eligible).values
    ev = lab & meta.project.isin(ev_ids).values
    meta_ev = meta[ev].reset_index(drop=True)
    n_proj, elig_ev = audit_design(meta_ev, config["min_projects_per_site"])
    assert set(elig_ev) == set(eligible), f"evaluation studies lost a body site: {elig_ev}"
    print(f"[optuna] final evaluation on {meta_ev.project.nunique()} evaluation studies, "
          f"{len(meta_ev)} labelled samples; picks {picks}")

    cols = ["latent", "h1", "h2", "lr", "epochs", "dropout", "batch", "transform"]
    runs = {}
    for label, trial in picks.items():
        r = trials[(trials.sampler == args.sampler) & (trials.trial == trial)].iloc[0]
        c = {**DEFAULT, "variant": "M2", **{k: r[k] for k in cols}}
        for k in ["latent", "h1", "h2", "epochs", "batch"]:
            c[k] = int(c[k])
        runs[f"{label}_trial{trial}"] = (c, {"site_bacc_tuning": r.site_bacc,
                                             "study_acc_tuning": r.study_acc})
    runs["M2_standard"] = ({**DEFAULT, "variant": "M2"}, {})
    runs["M0_standard"] = ({**DEFAULT, "variant": "M0"}, {})

    ckpt_path = out / "final_checkpoint.jsonl"
    done = load_checkpoint(ckpt_path)
    rows = []
    keep_awake(True)
    try:
        for name, (c, extra) in runs.items():
            key = f"{args.sampler}|{name}|" + "|".join(f"{k}={c[k]}" for k in sorted(c))
            if key in done:
                print(f"[optuna] {name}: from checkpoint (evaluated once already)")
                rows.append(done[key]["row"])
                continue
            print(f"\n[optuna] final: training {name} on every sample {c}")
            z, secs, mse = fit_latent(X, meta, c, config["random_state"], ev)
            Z = pd.DataFrame(z, columns=[f"z{j}" for j in range(c["latent"])])
            row, _ = run_condition(Z, meta_ev, config, name, [], "none")
            row.update({"model": name, "sampler": args.sampler, **{k: c[k] for k in cols},
                        "variant": c["variant"], "train_seconds": secs,
                        "final_recon_mse": round(mse, 5), **extra})
            append_checkpoint(ckpt_path, {"key": key, "row": row})
            rows.append(row)
        key = "raw_genus_evaluation_studies"
        if key in done:
            rows.append(done[key]["row"])
        else:
            print("\n[optuna] final: raw genus on the evaluation studies")
            Xe = X[ev].reset_index(drop=True)
            row, _ = run_condition(Xe, meta_ev, config, "raw_genus", [], "none")
            row.update({"model": "raw_genus", "sampler": args.sampler})
            append_checkpoint(ckpt_path, {"key": key, "row": row})
            rows.append(row)
    finally:
        keep_awake(False)
    res = pd.DataFrame(rows)
    res.insert(1, "n_evaluation_studies", meta_ev.project.nunique())
    res.insert(2, "n_evaluation_samples", len(meta_ev))
    res.to_csv(out / "final_eval.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["model", "lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap",
               "study_control_acc"]].to_string(index=False))
    return res, picks


TRANSFORM_STYLE = {"log1p_cp10k": ("o", "log1p(CP10k) input"),
                   "log1p_cp10k_standardised": ("^", "log1p(CP10k), standardised"),
                   "relative": ("s", "relative-abundance input")}
GUIDE = {"gp": "GP", "botorch": "BoTorch"}
PICK_OFFSET = {"pareto_best_site": (-9, 6, "right"), "pareto_lowest_study": (0, -78, "left"),
               "pareto_knee": (8, 6, "left")}


def figure(out, fig_path, sampler, picks=None):
    """Trials on the two objectives; marker = input transform, hollow grey = random start-up
    trial, filled blue = GP-guided trial, vermillion = Pareto front."""
    trials = pd.read_csv(out / "trials.csv")
    t = trials[trials.sampler == sampler]
    academic_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    start = (t.trial < 10).values
    for tr, (mk, _) in TRANSFORM_STYLE.items():
        m = (t["transform"] == tr).values
        ax.scatter(t.study_acc[m & start], t.site_bacc[m & start], s=32, marker=mk,
                   facecolors="white", edgecolors=GREY, linewidths=1.0, zorder=3)
        ax.scatter(t.study_acc[m & ~start], t.site_bacc[m & ~start], s=32, marker=mk,
                   color=BLUE, alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3)
    p = t[t.pareto].sort_values("study_acc")
    ax.step(p.study_acc, p.site_bacc, where="post", color=VERM, lw=1.3, zorder=2)
    ax.scatter(p.study_acc, p.site_bacc, s=70, facecolors="none", edgecolors=VERM,
               linewidths=1.3, zorder=4)
    if picks:
        for label, trial in picks.items():
            r = t[t.trial == trial].iloc[0]
            dx, dy, ha = PICK_OFFSET.get(label, (8, 6, "left"))
            ax.annotate(label.replace("pareto_", "").replace("_", " ") + f" (trial {trial})",
                        (r.study_acc, r.site_bacc), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=8, color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0,
                                        shrinkB=5))
    handles = [Line2D([], [], ls="", marker=mk, color=GREY, markerfacecolor="white", label=lab)
               for mk, lab in TRANSFORM_STYLE.values()]
    handles += [Line2D([], [], ls="", marker="o", markerfacecolor="white", color=GREY,
                       label="random start-up trial (hollow)"),
                Line2D([], [], ls="", marker="o", color=BLUE,
                       label=f"{GUIDE[sampler]}-guided trial (filled)"),
                Line2D([], [], color=VERM, lw=1.3, marker="o", markerfacecolor="none",
                       label="Pareto front")]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.set_xlabel("Study-identification accuracy on the tuning studies (lower is better)")
    ax.set_ylabel("Body-site balanced accuracy on the tuning\nstudies, GroupKFold(5) (higher is better)")
    ax.set_title(f"Optuna search for the study-conditioned autoencoder ({GUIDE[sampler]})")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"[plot] {fig_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_optuna")
    ap.add_argument("--fig", default="outputs/round5/fig_optuna_pareto.png")
    ap.add_argument("--trials", type=int, default=36)
    ap.add_argument("--sampler", choices=["gp", "botorch"], default="gp")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--split-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    base = yaml.safe_load(open(args.config))
    if base.get("max_unassigned_fraction") is not None:
        raise SystemExit("Task 6 runs on the pipeline default (max_unassigned_fraction: null)")
    config = rank_config(base, "genus")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)

    X, meta, eligible = load(config)
    split = make_split(meta, eligible, config["min_projects_per_site"], out)
    print(split.groupby(["role", "dominant_site"]).size().unstack(0).to_string())
    if args.split_only:
        return
    picks = None
    if args.final:
        _, picks = run_final(args, config, X, meta, eligible, split, out)
    else:
        run_search(args, config, X, meta, eligible, split, out)
    figure(out, Path(args.fig), args.sampler, picks)


if __name__ == "__main__":
    main()
