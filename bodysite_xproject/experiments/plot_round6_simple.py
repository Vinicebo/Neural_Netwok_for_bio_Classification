"""Two simple figures for the round 6 delivery (model on other databases).

fig_round6_three_databases.png  accuracy on new projects and project fingerprint,
                                raw genus vs study-conditioned autoencoder (M2), 3 databases
fig_round6_curated_by_site.png  curatedMetagenomicData: correct predictions per body site

Numbers are read from the result CSVs (means of 5 paired seeds):
    PRIME           outputs_seeds_round5/ablation_seeds.csv (A), outputs_dl/round5/dl_summary.csv (M2)
                    -- values typed below, see README "Round 5", Task 5
    Compendium      A: outputs/round6/compendium/model_runs.csv
                    M2: outputs/round7/compendium/reproduce/runs.csv (rerun)
    curated         outputs/round6/curated/model_summary.csv, model_per_site.csv

Run from bodysite_xproject/:
    python experiments/plot_round6_simple.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "round6"
RAW, AE = "#8c8c8c", "#0072B2"

plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def mean_of(path, cond, col):
    r = pd.read_csv(path)
    if "cond" not in r.columns:
        r["cond"] = r["condition"].str.split("/").str[0]
    return r.loc[r["cond"] == cond, col].mean()


def three_databases():
    comp_a = ROOT / "outputs/round6/compendium/model_runs.csv"
    comp_m2 = ROOT / "outputs/round7/compendium/reproduce/runs.csv"
    cur = pd.read_csv(ROOT / "outputs/round6/curated/model_summary.csv").set_index("cond")
    rows = [  # name, acc raw, acc AE, fingerprint raw, fingerprint AE
        ("PRIME\n(body site)", 0.626, 0.623, 0.896, 0.847),
        ("curated-\nMetagenomicData\n(body site)",
         cur.loc["A", "lopo_balacc_mean"], cur.loc["M2", "lopo_balacc_mean"],
         cur.loc["A", "study_control_acc_mean"], cur.loc["M2", "study_control_acc_mean"]),
        ("Human Microbiome\nCompendium\n(world region)",
         mean_of(comp_a, "A", "lopo_balacc"), mean_of(comp_m2, "M2", "lopo_balacc"),
         mean_of(comp_a, "A", "study_control_acc"), mean_of(comp_m2, "M2", "study_control_acc")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    titles = ["Accuracy on projects never seen in training\n(higher is better)",
              "How well the project can be identified\n(lower is better)"]
    for k, ax in enumerate(axes):
        x = range(len(rows))
        raw = [r[1 + 2 * k] for r in rows]
        ae = [r[2 + 2 * k] for r in rows]
        ax.bar([i - 0.2 for i in x], raw, 0.38, color=RAW, label="Raw data")
        ax.bar([i + 0.2 for i in x], ae, 0.38, color=AE, label="Autoencoder")
        for i in x:
            fmt = ".3f" if k == 0 else ".2f"
            ax.text(i - 0.2, raw[i] + 0.015, f"{raw[i]:{fmt}}", ha="center", fontsize=9.5)
            ax.text(i + 0.2, ae[i] + 0.015, f"{ae[i]:{fmt}}", ha="center", fontsize=9.5)
        ax.set_xticks(list(x))
        ax.set_xticklabels([r[0] for r in rows], fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.set_title(titles[k], fontsize=11.5)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_round6_three_databases.png", dpi=200)
    plt.close(fig)
    return rows


def curated_by_site():
    s = pd.read_csv(ROOT / "outputs/round6/curated/model_per_site.csv")
    s = s[s.cond.isin(["A", "M2"])]
    names = {"stool": "Stool", "oralcavity": "Mouth", "skin": "Skin"}
    order = ["stool", "oralcavity", "skin"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for j, (cond, color, label) in enumerate([("A", RAW, "Raw data"), ("M2", AE, "Autoencoder")]):
        v = [s[(s.cond == cond) & (s.site == site)].recall_mean.iloc[0] for site in order]
        xs = [i + (j - 0.5) * 0.38 for i in range(3)]
        ax.bar(xs, v, 0.38, color=color, label=label)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 0.01, f"{vi:.3f}", ha="center", fontsize=10)
    n = {site: s[s.site == site].n_scored.iloc[0] for site in order}
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{names[o]}\n({n[o]:,} samples)" for o in order])
    ax.set_ylim(0.7, 1.05)
    ax.set_ylabel("Share of samples predicted correctly\n(axis starts at 0.70)")
    ax.set_title("curatedMetagenomicData: correct predictions by body site", fontsize=11.5)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_round6_curated_by_site.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for r in three_databases():
        print(r)
    curated_by_site()
