"""Explainer figures requested in the 22/09 meeting (neutral, paper-style).

  fig5b_scores_by_rank.png          fig5 redrawn: body-site scores and the study-ID score in
                                    separate panels (different tasks, different chance levels)
  fig_methods_validation.png        schematic: how LOPO, mixed 5-fold and study control split
                                    the data into training and test
  fig3b_ablation_feature_sets.png   what the "unassigned" and "spurious" sets contain, and the
                                    scores of conditions A-D, drawn like fig5b (body-site and
                                    study-ID scores in separate panels)

Reads only saved artifacts (outputs/rank_comparison.csv, outputs_ablation/*,
outputs/spurious_taxa_candidates.csv, outputs_seeds/ablation_seeds_summary.csv). No retraining.

Run from bodysite_xproject/:
    python experiments/plot_round3_explainers.py
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "round3"
BLUE, VERM, SKY, GREY = "#0072B2", "#D55E00", "#56B4E9", "#7f7f7f"
GREEN, PURPLE = "#009E73", "#CC79A7"
N_STUDY_CLASSES = 87      # studies with >= 40 samples in the study control
N_SITES = 6


def academic_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": True, "legend.edgecolor": "#bbbbbb", "legend.framealpha": 1.0,
    })


# --------------------------------------------------------------------------- fig5b
def fig_scores_by_rank():
    rc = pd.read_csv(ROOT / "outputs" / "rank_comparison.csv")
    a = rc[rc.variant == "all_features"].set_index("rank").loc[["phylum", "order", "genus"]]
    x = range(3)
    labels = [f"{r.capitalize()}\n({int(n):,} taxa)" for r, n in zip(a.index, a.n_features)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    ax1.fill_between(x, a.lopo_balacc, a.mixed_baseline, color="#dddddd", alpha=0.7,
                     label="gap (mixed − LOPO)")
    ax1.plot(x, a.mixed_baseline, "-o", color=VERM, label="mixed 5-fold (upper bound)")
    ax1.plot(x, a.lopo_balacc, "-o", color=BLUE, label="LOPO (honest)")
    ax1.axhline(1 / N_SITES, ls="--", lw=1, color=GREY)
    ax1.text(-0.3, 1 / N_SITES + 0.015, f"chance = 1/{N_SITES}", color=GREY, fontsize=8.5,
             ha="left")
    for i in x:
        ax1.annotate(f"{a.mixed_baseline.iloc[i]:.2f}", (i, a.mixed_baseline.iloc[i]),
                     xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
        ax1.annotate(f"{a.lopo_balacc.iloc[i]:.2f}", (i, a.lopo_balacc.iloc[i]),
                     xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5)
    ax1.set_title("Body-site classification (6 body sites)")
    ax1.set_ylabel("Balanced accuracy")

    ax2.plot(x, a.study_control_acc, "-o", color="#009E73", label="study control")
    ax2.axhline(1 / N_STUDY_CLASSES, ls="--", lw=1, color=GREY)
    ax2.text(-0.3, 1 / N_STUDY_CLASSES + 0.015, f"chance = 1/{N_STUDY_CLASSES}", color=GREY,
             fontsize=8.5, ha="left")
    for i in x:
        ax2.annotate(f"{a.study_control_acc.iloc[i]:.2f}", (i, a.study_control_acc.iloc[i]),
                     xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    ax2.set_title(f"Study identification ({N_STUDY_CLASSES} studies)")
    ax2.set_ylabel("Accuracy")

    for ax in (ax1, ax2):
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Taxonomic rank")
        ax.grid(axis="x", visible=False)
    ax1.legend(loc="upper left")
    ax2.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5b_scores_by_rank.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ methods schematic
def fig_methods():
    lengths = [7.0, 5.0, 6.2, 4.0, 6.6, 3.4]      # studies of different sizes
    rows = [6.2 - i * 0.85 for i in range(len(lengths))]
    panels = [
        ("LOPO (leave-one-project-out)", "Model predicts: body site",
         "Test = one whole study the model has never seen.\nRepeated once per study "
         "(92 studies), predictions pooled.",
         "lopo"),
        ("Mixed 5-fold cross-validation", "Model predicts: body site",
         "Test = 20% of the samples of every study;\nthe rest of each study is in training. "
         "Repeated 5 times.",
         "mixed"),
        ("Study control", f"Model predicts: which study ({N_STUDY_CLASSES} options)",
         "Test = one third of every study (3-fold).\nThe model must name the study the "
         "sample came from.",
         "study"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (title, target, caption, kind) in zip(axes, panels):
        ax.set_xlim(-1.9, 8.2)
        ax.set_ylim(0.2, 7.9)
        ax.axis("off")
        ax.text(-1.9, 7.55, title, fontsize=11.5, fontweight="bold", va="center")
        ax.text(-1.9, 6.95, target, fontsize=9.5, style="italic", va="center")
        for i, (y, L) in enumerate(zip(rows, lengths)):
            ax.text(-0.15, y, f"Study {i + 1}", ha="right", va="center", fontsize=9)
            if kind == "lopo":
                segs = [(0, L, VERM if i == 2 else SKY)]
            elif kind == "mixed":
                segs = [(0, 0.4 * L, SKY), (0.4 * L, 0.2 * L, VERM), (0.6 * L, 0.4 * L, SKY)]
            else:
                segs = [(0, L / 3, SKY), (L / 3, L / 3, VERM), (2 * L / 3, L / 3, SKY)]
            for x0, w, c in segs:
                ax.add_patch(Rectangle((x0, y - 0.3), w, 0.6, facecolor=c,
                                       edgecolor="white", linewidth=1.2))
        ax.text(-1.9, 0.95, caption, fontsize=9, va="center", linespacing=1.4)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=SKY, label="training samples"),
                        Rectangle((0, 0), 1, 1, facecolor=VERM, label="test samples")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.955, "Bar length = number of samples in the study. One fold of each "
             "scheme is shown.", ha="center", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.9, bottom=0.13, wspace=0.08)
    fig.savefig(OUT / "fig_methods_validation.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------- ablation feature sets
def pretty(t):
    if t == "Unassigned;__":
        return "Unassigned (no domain)"
    if t.endswith(";__"):
        return t.split(";")[0].replace("d__", "") + ", unclassified at phylum"
    return t.split("p__")[-1]


def seeds_sentence():
    """'B - A across N seeds: ...' from outputs_seeds/, or '' if that run is missing."""
    path = ROOT / "outputs_seeds" / "ablation_seeds_summary.csv"
    if not path.exists():
        return ""
    s = pd.read_csv(path)
    s = s[(s["rank"] == "phylum") & (s.condition == "B_minus_A")].set_index("metric")
    if s.empty:
        return ""
    f = lambda m: f"{s.loc[m, 'mean']:+.3f} ± {s.loc[m, 'sd']:.3f}".replace("-", "−")  # noqa: E731
    return (f" B − A across {int(s.loc['lopo_balacc', 'n_seeds'])} seeds: LOPO "
            f"{f('lopo_balacc')}, gap {f('gap')}, study control {f('study_control_acc')}.")


def fig_ablation_sets():
    """Same visual language as fig5b: the feature sets on the left, then the body-site scores
    and the study-identification score of conditions A-D in separate panels (different tasks,
    different chance levels)."""
    res = json.load(open(ROOT / "outputs_ablation" / "ablation_results.json"))
    fs, frac = res["feature_sets"], res["count_fraction"]
    summ = pd.read_csv(ROOT / "outputs_ablation" / "ablation_summary.csv")
    summ = summ[summ.normalization == "none"].set_index("condition")
    abund = pd.read_csv(ROOT / "outputs" / "spurious_taxa_candidates.csv").set_index("taxon")[
        "mean_rel_abundance"]

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14, 4.9),
                                        gridspec_kw={"width_ratios": [1.25, 1.15, 0.85]})

    # --- (1) what each set contains: one dot per removed column, log scale ---
    u, s, both = set(fs["unassigned"]), set(fs["spurious"]), set(fs["overlap"])
    groups = [(sorted(u - both, key=lambda t: -abund[t]), SKY, "set U only"),
              (sorted(both, key=lambda t: -abund[t]), PURPLE, "in both sets"),
              (sorted(s - both, key=lambda t: -abund[t]), VERM, "set S only")]
    rows = [(t, c) for taxa, c, _ in groups for t in taxa]
    y = list(range(len(rows)))[::-1]
    floor = 1e-8   # never-zero guard for the log axis
    for yy, (t, c) in zip(y, rows):
        v = max(abund[t], floor)
        ax0.plot([floor, v], [yy, yy], color="#cccccc", lw=1, zorder=1)
        ax0.scatter(v, yy, s=42, color=c, edgecolors="white", linewidths=0.6, zorder=3)
    ax0.set_xscale("log")
    ax0.set_xlim(floor, 0.1)
    ax0.set_xticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax0.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: {1e-7: "0.00001%", 1e-5: "0.001%", 1e-3: "0.1%", 1e-1: "10%"}.get(v, "")))
    ax0.xaxis.set_minor_formatter(NullFormatter())
    ax0.set_yticks(y)
    ax0.set_yticklabels([pretty(t) for t, _ in rows], fontsize=8.5)
    ax0.set_ylim(-0.7, len(rows) - 0.3)
    ax0.grid(axis="y", visible=False)
    ax0.set_xlabel("Mean relative abundance (log scale)")
    ax0.set_title("Columns removed by each set")
    ax0.legend(handles=[Line2D([], [], ls="", marker="o", color=SKY,
                               label=f"set U, unassigned ({len(u)} columns, "
                                     f"{frac['unassigned']:.1%} of reads)"),
                        Line2D([], [], ls="", marker="o", color=VERM,
                               label=f"set S, spurious ({len(s)} columns, "
                                     f"{frac['spurious']:.1%} of reads)"),
                        Line2D([], [], ls="", marker="o", color=PURPLE, label="in both sets")],
               loc="lower right", fontsize=8)

    # --- (2) body-site scores and (3) study identification, per condition ---
    spec = [("A_baseline", "A\nnone removed"), ("B_minus_unassigned", "B\n− set U"),
            ("C_minus_unassigned_and_spurious", "C\n− U and S"),
            ("D_minus_spurious_only", "D\n− set S")]
    x = range(len(spec))
    labels = [f"{lab}\n({int(summ.loc[k, 'n_features'])} taxa)" for k, lab in spec]
    lopo = [summ.loc[k, "lopo_balacc"] for k, _ in spec]
    mixed = [summ.loc[k, "mixed_baseline"] for k, _ in spec]
    ctrl = [summ.loc[k, "study_control_acc"] for k, _ in spec]

    for ax in (ax1, ax2):     # light band behind condition B, the one that helps
        ax.axvspan(0.55, 1.45, color=SKY, alpha=0.15, zorder=0, lw=0)
    for i in x:
        ax1.plot([i, i], [lopo[i], mixed[i]], color="#bbbbbb", lw=6, solid_capstyle="butt",
                 zorder=1)
        ax1.annotate(f"{mixed[i]:.3f}", (i, mixed[i]), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=8.5)
        ax1.annotate(f"{lopo[i]:.3f}", (i, lopo[i]), xytext=(0, -14),
                     textcoords="offset points", ha="center", fontsize=8.5)
    ax1.plot(x, mixed, "o", color=VERM, zorder=3, label="mixed 5-fold (upper bound)")
    ax1.plot(x, lopo, "o", color=BLUE, zorder=3, label="LOPO (honest)")
    ax1.axhline(1 / N_SITES, ls="--", lw=1, color=GREY)
    ax1.text(-0.4, 1 / N_SITES + 0.015, f"chance = 1/{N_SITES}", color=GREY, fontsize=8.5,
             ha="left")
    ax1.set_title("Body-site classification (6 body sites)")
    ax1.set_ylabel("Balanced accuracy")
    ax1.legend(handles=[Rectangle((0, 0), 1, 1, facecolor="#bbbbbb", label="gap (mixed − LOPO)"),
                        Line2D([], [], ls="", marker="o", color=VERM,
                               label="mixed 5-fold (upper bound)"),
                        Line2D([], [], ls="", marker="o", color=BLUE, label="LOPO (honest)")],
               loc="upper right")

    ax2.plot(x, ctrl, "o", color=GREEN, zorder=3, label="study control")
    for i in x:
        ax2.annotate(f"{ctrl[i]:.3f}", (i, ctrl[i]), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=8.5)
    ax2.axhline(1 / N_STUDY_CLASSES, ls="--", lw=1, color=GREY)
    ax2.text(-0.4, 1 / N_STUDY_CLASSES + 0.015, f"chance = 1/{N_STUDY_CLASSES}", color=GREY,
             fontsize=8.5, ha="left")
    ax2.set_title(f"Study identification ({N_STUDY_CLASSES} studies)")
    ax2.set_ylabel("Accuracy")
    ax2.legend(loc="center right")

    for ax in (ax1, ax2):
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.5, len(spec) - 0.5)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Ablation condition")
        ax.grid(axis="x", visible=False)

    fig.text(0.01, 0.01,
             "Phylum level, raw counts, 92 held-out studies, seed 42. Set U: the taxonomy stops "
             "before phylum level (';__'). Set S: permutation importance for the study ≥ 5× that "
             "for body site.\nGap = mixed 5-fold − LOPO." + seeds_sentence(),
             fontsize=8.5, color="#333333", ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig3b_ablation_feature_sets.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    academic_style()
    fig_scores_by_rank()
    fig_methods()
    fig_ablation_sets()
    print(f"[plot] saved to {OUT}")


if __name__ == "__main__":
    main()
