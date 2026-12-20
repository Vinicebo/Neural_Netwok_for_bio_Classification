"""Confusion matrices and accuracy / precision / recall bars for the DEBIAS-M and PCA/NMF rounds.

The layout follows the confusion-matrix template used in the user's reference video
(Hashtag Programação, "Avaliando um Modelo de Classificação"): model predictions in the columns
under a "MODEL" header, the true labels in the rows beside a "TRUE (DATA)" header, correct cells
(diagonal) in green and errors in red. Each cell shows the share of the row's samples (recall
per class). After the matrices come the three metrics the video computes: accuracy, precision
and recall.

Inputs (seed 0 per-sample LOPO predictions, each checked against its saved metrics CSV when made):
    outputs/phase0/predictions/{A,M0,M2}_lopo_s0.csv.gz            PRIME, raw genus and autoencoders
    outputs/linear_controls/predictions/{P0,P1}_lopo_s0.csv.gz       PRIME, PCA (linear_predictions.py)
    outputs/debiasm/compendium/predictions_s0.csv.gz               Compendium A and D (debiasm_predictions.py)
Study control, 5 seeds: outputs_seeds_round5/ablation_seeds.csv, outputs_dl/round5/dl_runs.csv,
    outputs/linear_controls/runs.csv, outputs/debiasm/compendium/debiasm_runs.csv

Writes outputs/meeting_after_24nov/figures/:
    fig1_confusion_prime.png, fig2_confusion_compendium.png,
    fig3_metrics_prime.png, fig4_metrics_compendium.png, metrics_seed0.csv

Run from bodysite_xproject/ (main environment):
    python experiments/plot_video_style.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,  # noqa: E402
                             confusion_matrix, precision_score, recall_score)

FIG = Path("outputs/meeting_after_24nov/figures")
GREEN, RED = "#1e8a3e", "#c62828"
INK, MUTED, GRID = "#1f1f1f", "#5f5e5a", "#e6e5e1"
SHORT = {"Europe and Northern America": "Europe & N. America",
         "Eastern and South-Eastern Asia": "E. & SE Asia", "Central and Southern Asia": "C. & S. Asia",
         "Australia/New Zealand": "Australia/NZ", "Latin America and the Caribbean": "Latin America",
         "Northern Africa and Western Asia": "N. Africa & W. Asia", "Sub-Saharan Africa": "Sub-Saharan Africa"}
NAME = {"A": "A: raw genus", "M0": "M0: autoencoder", "M2": "M2: autoencoder + study",
        "P0": "P0: PCA, all samples", "P1": "P1: PCA, training only",
        "D": "D: DEBIAS-M + forest", "D_head": "D: DEBIAS-M linear head"}
BAR = {"accuracy": "#9aa5b1", "precision": "#2a78d6", "recall": "#1baf7a"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
})


def short(s):
    return SHORT.get(s, s)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def tint(color, v):
    """White blended toward color by v in [0, 1]."""
    c = np.array(to_rgb(color))
    return tuple(1 - (1 - c) * (0.12 + 0.6 * v))


# ---------------------------------------------------------------- data
def prime_predictions():
    src = {m: Path(f"outputs/phase0/predictions/{m}_lopo_s0.csv.gz") for m in ["A", "M0", "M2"]}
    src.update({m: Path(f"outputs/linear_controls/predictions/{m}_lopo_s0.csv.gz") for m in ["P0", "P1"]})
    return {m: (lambda d: (d.site_true.values, d.site_pred.values))(pd.read_csv(p))
            for m, p in src.items()}


def compendium_predictions():
    d = pd.read_csv("outputs/debiasm/compendium/predictions_s0.csv.gz")
    d = d[d.scored]
    y = d.region_true.values
    return {"A": (y, d.pred_A.values), "D": (y, d.pred_D.values), "D_head": (y, d.pred_D_head.values)}


def metrics(preds, labels):
    rows = []
    for m, (y, p) in preds.items():
        rows.append({"model": m, "n": len(y),
                     "accuracy": accuracy_score(y, p),
                     "precision": precision_score(y, p, labels=labels, average="macro", zero_division=0),
                     "recall": recall_score(y, p, labels=labels, average="macro", zero_division=0),
                     "balanced_accuracy": balanced_accuracy_score(y, p)})
    return pd.DataFrame(rows)


def study_control_prime():
    a = pd.read_csv("outputs_seeds_round5/ablation_seeds.csv")
    a = a[(a["rank"] == "genus") & (a.condition == "A")].study_control_acc
    d = pd.read_csv("outputs_dl/round5/dl_runs.csv")
    lin = pd.read_csv("outputs/linear_controls/runs.csv")
    out = {"A": a}
    for m in ["M0", "M2"]:
        out[m] = d[d.condition.str.startswith(f"{m}_z32_ep30/")].study_control_acc
    for m in ["P0", "P1"]:
        out[m] = lin[lin.arm == m].study_control_acc
    return out


def study_control_compendium():
    r = pd.read_csv("outputs/debiasm/compendium/debiasm_runs.csv")
    return {m: r[r.condition.str.startswith(f"{m}/")].study_control_acc for m in ["A", "D"]}


# ---------------------------------------------------------------- figures
def matrix_panel(ax, y, p, order, title, fs=8.5):
    cm = confusion_matrix(y, p, labels=order).astype(float)
    n_row = cm.sum(1, keepdims=True)
    share = np.divide(cm, n_row, out=np.zeros_like(cm), where=n_row > 0)
    k = len(order)
    for i in range(k):
        for j in range(k):
            v = share[i, j]
            ok = i == j
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=1, edgecolor="white",
                                       facecolor=tint(GREEN if ok else RED, v) if (ok or v >= 0.005)
                                       else "#fafafa"))
            if ok or v >= 0.005:
                ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=fs,
                        color=GREEN if ok else RED, fontweight="bold" if ok else "normal")
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(k - 0.5, -0.5)
    lab = [short(c) for c in order]
    ax.set_xticks(range(k), lab, rotation=40, ha="left")
    ax.xaxis.tick_top()
    ax.set_yticks(range(k), [f"{c}  (n={int(n)})" for c, n in zip(lab, n_row.ravel())])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, pad=8, loc="center")
    ax.set_xlabel("MODEL (predicted)", fontweight="bold", color=INK, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("TRUE (DATA)", fontweight="bold", color=INK)


def fig_confusion(preds, models, order, name, suptitle, ncols):
    nrows = int(np.ceil(len(models) / ncols))
    w = 4.3 if len(order) <= 6 else 4.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols + 1.2, w * nrows + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, models):
        y, p = preds[m]
        matrix_panel(ax, y, p, order, f"{NAME[m]}\nbalanced accuracy {balanced_accuracy_score(y, p):.3f}")
    for ax in axes[len(models):]:
        ax.axis("off")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, -0.01, "Each cell: share of the row's samples (true class) predicted as the column's "
             "class. Green = correct (diagonal), red = error. LOPO, seed 0.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    save(fig, name)


def fig_metrics(met, ctrl, models, name, suptitle, chance, ctrl_note, target):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.6]})
    x = np.arange(len(models))
    w = 0.26
    met = met.set_index("model").loc[models]
    for i, key in enumerate(["accuracy", "precision", "recall"]):
        vals = met[key].values
        bars = ax.bar(x + (i - 1) * w, vals, w, color=BAR[key], label=key)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5,
                    color=INK)
    ax.axhline(chance, color=MUTED, linestyle=":", linewidth=1, label=f"chance recall ({chance:.2f})")
    ax.set_xticks(x, [NAME[m].replace(": ", ":\n") for m in models], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (higher is better)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper right", fontsize=8.5)
    ax.set_title(f"{target} on held-out studies (LOPO, seed 0)")

    cm = [m for m in models if m in ctrl]
    mean = [ctrl[m].mean() for m in cm]
    sd = [ctrl[m].std() for m in cm]
    bars = bx.bar(range(len(cm)), mean, 0.6, yerr=sd, color="#b0473b", capsize=3)
    for b, v, s in zip(bars, mean, sd):
        bx.text(b.get_x() + b.get_width() / 2, v + s + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    bx.set_xticks(range(len(cm)), cm)
    bx.set_ylim(0, 1.05)
    bx.set_ylabel("study control (lower is better)")
    bx.grid(axis="y", color=GRID, linewidth=0.8)
    bx.set_axisbelow(True)
    bx.set_title(f"Study control ({ctrl_note})")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, -0.03, "Accuracy = share of all samples correct (dominated by the largest class). "
             "Precision and recall are macro averages over classes; macro recall is the balanced "
             "accuracy reported in the README.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    save(fig, name)


def main():
    pp = prime_predictions()
    order_p = list(pd.Series(pp["A"][0]).value_counts().index)
    cp = compendium_predictions()
    order_c = list(pd.Series(cp["A"][0]).value_counts().index)

    mp, mc = metrics(pp, order_p), metrics(cp, order_c)
    mp.insert(0, "database", "PRIME")
    mc.insert(0, "database", "Compendium")
    allm = pd.concat([mp, mc], ignore_index=True)
    FIG.mkdir(parents=True, exist_ok=True)
    allm.round(4).to_csv(FIG / "metrics_seed0.csv", index=False)
    print(allm.round(4).to_string(index=False))

    fig_confusion(pp, ["A", "M2", "P1", "M0"], order_p, "fig1_confusion_prime.png",
                  "PRIME body site: raw genus, autoencoders and PCA", ncols=2)
    fig_confusion(cp, ["A", "D"], order_c, "fig2_confusion_compendium.png",
                  "Compendium world region: raw genus against DEBIAS-M", ncols=2)
    fig_metrics(mp, study_control_prime(), ["A", "M0", "M2", "P0", "P1"], "fig3_metrics_prime.png",
                "PRIME: PCA matches the autoencoders", 1 / len(order_p), "5 seeds, mean ± SD", "Body site")
    fig_metrics(mc, study_control_compendium(), ["A", "D", "D_head"], "fig4_metrics_compendium.png",
                "Compendium: DEBIAS-M lowers the study control and region accuracy together",
                1 / len(order_c), "5 seeds, mean ± SD", "World region")
    print(f"[plot] figures in {FIG}")


if __name__ == "__main__":
    main()
