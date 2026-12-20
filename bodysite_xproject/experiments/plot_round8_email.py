"""Classic performance charts for email_rodada8.md: raw genus (A), PCA(32) per fold (P1) and DEBIAS-M + forest (D),
on PRIME (body site) and the Compendium (world region).

Per database, from the saved per-sample predictions of seed 0 (hard labels; no class probabilities were saved,
so there is no ROC or precision-recall curve):
    confusion matrices, one panel per arm, each cell the share of the true class;
    precision, recall and F1 for each class, three bars (arms) per class.
Then one figure with the overall metrics and the study fingerprint, mean +- SD over seeds 0-4.

Gate: before drawing, the seed-0 accuracy, balanced accuracy, weighted F1 and macro F1 recomputed from the
predictions must equal the seed-0 row of the saved run CSV (2e-4); the script stops otherwise.

Inputs (all under bodysite_xproject/):
    PRIME, 10 folds by study (T4): outputs/debiasm/prime/predictions/{A,P1,D}_s0.csv.gz, outputs/debiasm/prime/runs.csv
    Compendium, 10 folds by project, scored on 263 projects (T1, T5): outputs/compendium_linear/predictions/{A,P1}_s0.csv.gz,
        outputs/compendium_linear/runs.csv, outputs/debiasm/compendium/predictions_s0.csv.gz,
        outputs/compendium_linear/d_full_metrics.csv
Writes resultados_email_rodada8/: fig_*.png, perclass_seed0.csv, overall_5seeds.csv, gate.csv

Run from bodysite_xproject/ (main environment):
    python experiments/plot_round8_email.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,  # noqa: E402
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_video_style as pv  # noqa: E402  (matrix_panel, short, tint; sets the shared rcParams)

OUT = Path("resultados_email_rodada8")
INK, MUTED, GRID = pv.INK, pv.MUTED, pv.GRID
# categorical slots 1 to 3 of the dataviz skill's palette; validated all-pairs (light surface)
ARMS = [("A", "Raw genus", "#257de0"), ("P1", "PCA(32)", "#f47230"), ("D", "DEBIAS-M + forest", "#00b894")]
TOL = 2e-4


# ---------------------------------------------------------------- data
def prime_pred(arm):
    d = pd.read_csv(f"outputs/debiasm/prime/predictions/{arm}_s0.csv.gz")
    d = d[d.scored]
    return d.site_true.values, (d.pred_rf if arm == "D" else d.pred).values


def comp_pred(arm):
    if arm == "D":
        d = pd.read_csv("outputs/debiasm/compendium/predictions_s0.csv.gz")
        d = d[d.scored]
        return d.region_true.values, d.pred_D.values
    d = pd.read_csv(f"outputs/compendium_linear/predictions/{arm}_s0.csv.gz")
    d = d[d.scored]
    return d.region.values, d.pred.values


def four(y, p):
    return {"accuracy": accuracy_score(y, p), "balacc": balanced_accuracy_score(y, p),
            "f1_weighted": f1_score(y, p, average="weighted", zero_division=0),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0)}


def saved_seed0():
    """Seed-0 row of the saved run CSVs, as the same four metrics."""
    out = {"PRIME": {}, "Compendium": {}}
    r = pd.read_csv("outputs/debiasm/prime/runs.csv")
    for arm, _, _ in ARMS:
        x = r[(r.arm == arm) & (r.seed == 0)].iloc[0]
        out["PRIME"][arm] = {"accuracy": x.kfold_accuracy, "balacc": x.kfold_balacc,
                             "f1_weighted": x.kfold_f1_weighted, "macro_f1": x.kfold_macro_f1}
    r = pd.read_csv("outputs/compendium_linear/runs.csv")
    d = pd.read_csv("outputs/compendium_linear/d_full_metrics.csv")
    for arm, _, _ in ARMS:
        x = (d[d.seed == 0] if arm == "D" else r[(r.arm == arm) & (r.seed == 0)]).iloc[0]
        out["Compendium"][arm] = {"accuracy": x.lopo_accuracy, "balacc": x.lopo_balacc,
                                  "f1_weighted": x.lopo_f1_weighted, "macro_f1": x.lopo_macro_f1}
    return out


def five_seeds():
    """Mean and SD (n - 1) over seeds 0-4 of the four metrics and the study fingerprint, per database and arm."""
    rows = []
    r = pd.read_csv("outputs/debiasm/prime/runs.csv")
    for arm, _, _ in ARMS:
        x = r[r.arm == arm]
        for k, col in [("accuracy", "kfold_accuracy"), ("balacc", "kfold_balacc"), ("f1_weighted", "kfold_f1_weighted"),
                       ("macro_f1", "kfold_macro_f1"), ("fingerprint", "study_control_acc")]:
            rows.append(("PRIME", arm, k, x[col].mean(), x[col].std(ddof=1), len(x)))
    r = pd.read_csv("outputs/compendium_linear/runs.csv")
    d = pd.read_csv("outputs/compendium_linear/d_full_metrics.csv")
    for arm, _, _ in ARMS:
        x = d if arm == "D" else r[r.arm == arm]
        for k, col in [("accuracy", "lopo_accuracy"), ("balacc", "lopo_balacc"), ("f1_weighted", "lopo_f1_weighted"),
                       ("macro_f1", "lopo_macro_f1"), ("fingerprint", "study_control_acc")]:
            rows.append(("Compendium", arm, k, x[col].mean(), x[col].std(ddof=1), len(x)))
    return pd.DataFrame(rows, columns=["database", "arm", "metric", "mean", "sd", "n_seeds"])


# ---------------------------------------------------------------- figures
def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.05)


def fig_confusion(preds, order, title, name, w):
    fig, axes = plt.subplots(1, 3, figsize=(w * 3 + 1.2, w + 0.9))
    for ax, (arm, label, _) in zip(axes, ARMS):
        y, p = preds[arm]
        pv.matrix_panel(ax, y, p, order, f"{label}\nbalanced accuracy {balanced_accuracy_score(y, p):.3f}", fs=12)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.01, "Each cell: share of the true class (row) predicted as the column's class. Green = correct, "
             "red = error. Seed 0.", color=MUTED, fontsize=10)
    fig.tight_layout()
    pv.FIG = OUT
    pv.save(fig, name)


def perclass_table(preds, order):
    rows = []
    for arm, label, _ in ARMS:
        y, p = preds[arm]
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=order, zero_division=0)
        for c, a, b, f, s in zip(order, pr, rc, f1, sup):
            rows.append({"arm": arm, "class": c, "precision": a, "recall": b, "f1": f, "support": int(s)})
    return pd.DataFrame(rows)


def fig_perclass(tab, order, title, name):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    x = np.arange(len(order))
    w = 0.26
    sup = tab[tab.arm == "A"].set_index("class").loc[order, "support"]
    lab = [f"{pv.short(c)}\n(n={int(sup[c]):,})" for c in order]
    for ax, (key, ttl) in zip(axes, [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        for i, (arm, label, color) in enumerate(ARMS):
            v = tab[tab.arm == arm].set_index("class").loc[order, key].values
            ax.bar(x + (i - 1) * w, v, w - 0.03, color=color, label=label)
        ax.set_xticks(x, lab, fontsize=9, rotation=30, ha="right")
        ax.set_title(f"{ttl} per class", fontsize=12)
        style_axes(ax)
    axes[0].set_ylabel("score (higher is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.03, "Classes are ordered by size. Seed 0. A missing bar is a score of 0. The values behind the "
             "bars are in perclass_seed0.csv.", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=11, bbox_to_anchor=(0.99, 1.0))
    pv.FIG = OUT
    pv.save(fig, name)


def fig_overall(ov, name):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), gridspec_kw={"width_ratios": [3.2, 1.6]})
    metrics = [("accuracy", "Accuracy"), ("balacc", "Balanced\naccuracy"), ("f1_weighted", "F1\n(weighted)"),
               ("macro_f1", "Macro F1")]
    heads = {"PRIME": "PRIME, body site (10 folds by study, 5 seeds)",
             "Compendium": "Compendium, world region (10 folds by project, 5 seeds)"}
    for r, db in enumerate(["PRIME", "Compendium"]):
        ax, bx = axes[r]
        x = np.arange(len(metrics))
        w = 0.26
        for i, (arm, label, color) in enumerate(ARMS):
            s = ov[(ov.database == db) & (ov.arm == arm)].set_index("metric")
            m = [s.loc[k, "mean"] for k, _ in metrics]
            e = [s.loc[k, "sd"] for k, _ in metrics]
            bars = ax.bar(x + (i - 1) * w, m, w - 0.03, yerr=e, color=color, label=label, capsize=2,
                          error_kw={"ecolor": INK, "elinewidth": 1})
            for b, v in zip(bars, m):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=8.5, color=INK,
                        rotation=90, va="bottom")
        ax.set_xticks(x, [m[1] for m in metrics])
        ax.set_title(f"{heads[db]}: performance on held-out data", fontsize=11.5)
        ax.set_ylabel("score (higher is better)")
        style_axes(ax)
        ax.set_ylim(0, 1.15)
        if r == 0:
            ax.legend(loc="upper center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.0))
        for i, (arm, label, color) in enumerate(ARMS):
            s = ov[(ov.database == db) & (ov.arm == arm) & (ov.metric == "fingerprint")].iloc[0]
            b = bx.bar(i, s["mean"], 0.62, yerr=s["sd"], color=color, capsize=3, error_kw={"ecolor": INK, "elinewidth": 1})
            bx.text(i, s["mean"] + 0.03, f"{s['mean']:.3f}", ha="center", fontsize=10, color=INK)
        bx.set_xticks(range(3), [a[1].replace(" + ", "\n+ ").replace("DEBIAS-M", "DEBIAS-M") for a in ARMS], fontsize=9)
        bx.set_title("Study fingerprint (lower is better)", fontsize=11.5)
        style_axes(bx)
        bx.set_ylim(0, 1.15)
    fig.suptitle("Overall performance and study fingerprint: raw genus, PCA(32) and DEBIAS-M",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.01, "Bars are the mean over seeds 0 to 4; whiskers are the standard deviation (n - 1). Micro F1 "
             "equals accuracy and is not drawn. The fingerprint is the accuracy of a forest that guesses the study.",
             color=MUTED, fontsize=10)
    fig.tight_layout()
    pv.FIG = OUT
    pv.save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)
    prime = {a: prime_pred(a) for a, _, _ in ARMS}
    comp = {a: comp_pred(a) for a, _, _ in ARMS}
    saved = saved_seed0()
    gate = []
    for db, preds in [("PRIME", prime), ("Compendium", comp)]:
        for arm, _, _ in ARMS:
            y, p = preds[arm]
            mine, ref = four(y, p), saved[db][arm]
            for k in mine:
                gate.append({"database": db, "arm": arm, "metric": k, "n": len(y), "from_predictions": round(mine[k], 5),
                             "saved_run": round(float(ref[k]), 5), "diff": round(mine[k] - float(ref[k]), 5)})
    gate = pd.DataFrame(gate)
    gate.to_csv(OUT / "gate.csv", index=False)
    print(gate.to_string(index=False))
    bad = gate[gate["diff"].abs() > TOL]
    if len(bad):
        raise SystemExit(f"GATE FAILED (> {TOL}):\n{bad.to_string(index=False)}")
    print(f"[gate] {len(gate)} values match the saved seed-0 rows within {TOL}")

    order_p = list(pd.Series(prime["A"][0]).value_counts().index)
    order_c = list(pd.Series(comp["A"][0]).value_counts().index)
    fig_confusion(prime, order_p, "PRIME, body site: confusion matrices (10 folds by study)", "fig_prime_confusion.png", 5.0)
    fig_confusion(comp, order_c, "Compendium, world region: confusion matrices (10 folds by project)",
                  "fig_compendium_confusion.png", 5.6)
    tp, tc = perclass_table(prime, order_p), perclass_table(comp, order_c)
    pd.concat([tp.assign(database="PRIME"), tc.assign(database="Compendium")]).round(4).to_csv(
        OUT / "perclass_seed0.csv", index=False)
    counts = []
    for db, preds, order in [("PRIME", prime, order_p), ("Compendium", comp, order_c)]:
        for arm, _, _ in ARMS:
            y, p = preds[arm]
            for c in order:
                counts.append({"database": db, "arm": arm, "class": c, "predicted_as_class": int((p == c).sum()),
                               "correct": int(((p == c) & (y == c)).sum()), "true_in_class": int((y == c).sum())})
    pd.DataFrame(counts).to_csv(OUT / "predicted_counts_seed0.csv", index=False)
    fig_perclass(tp, order_p, "PRIME, body site: precision, recall and F1 per class", "fig_prime_perclass.png")
    fig_perclass(tc, order_c, "Compendium, world region: precision, recall and F1 per class",
                 "fig_compendium_perclass.png")
    ov = five_seeds()
    ov.round(5).to_csv(OUT / "overall_5seeds.csv", index=False)
    print(ov.round(4).to_string(index=False))
    fig_overall(ov, "fig_overall.png")
    print(f"[plot] figures in {OUT}")


if __name__ == "__main__":
    main()
