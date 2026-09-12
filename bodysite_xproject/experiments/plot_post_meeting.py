"""Figures for the post-meeting round, drawn from the saved results only.

Reads the CSV/JSON artifacts the post-meeting experiments wrote (no model is retrained)
and saves one PNG per result to outputs/figures/:

  fig1_vocab_by_rank.png            Task 3.0  vocabulary size and taxa present per sample
  fig2_confound_body_sites.png      Task 1    abundance vs number of body sites per study
  fig3_ablation_deltas.png          Task 2    change vs baseline A, phylum and genus
  fig4_ablation_removed_share.png   Task 2    what the removed feature sets hold
  fig5_rank_comparison.png          Task 3    LOPO / mixed / study control by rank, and gap
  fig6_per_class_f1_by_rank.png     Task 3    per-class LOPO F1 by rank
  fig7_tfidf_vs_permutation.png     Task 4    TF-IDF rank vs permutation-importance rank
  fig8_genus_study_vs_bodysite.png  Task 3    Prevotella and the core gut genera
  fig9_leakage_and_schemes.png      checks    accession-proxy leakage, class schemes

Colours: slots 1-3 of the reference categorical palette (validated all-pairs, light
mode) and a single-hue blue ramp for the ordered ranks (validated as ordinal). Every
figure is a view of a CSV/JSON listed in its footer, which doubles as its table view.

Run from bodysite_xproject/:
    python experiments/plot_post_meeting.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DEEMPH = "#c3c2b7"
RANKS = ["phylum", "order", "genus"]
RANK_RAMP = {"phylum": "#86b6ef", "order": "#2a78d6", "genus": "#104281"}
RANK_DIRS = {"phylum": "outputs", "order": "outputs_order", "genus": "outputs_genus"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.labelsize": 8.5,
    "axes.titlelocation": "left", "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2,
})


# ---------------------------------------------------------------------------- helpers
def frame(size, title, subtitle, source):
    """Figure with a title, a one-line takeaway and the source artifact in the footer."""
    w, h = size
    fig = plt.figure(figsize=size)
    fig.text(0.2 / w, 1 - 0.2 / h, title, ha="left", va="top", fontsize=12.5,
             fontweight="semibold", color=INK)
    fig.text(0.2 / w, 1 - 0.52 / h, subtitle, ha="left", va="top", fontsize=9,
             color=INK2, linespacing=1.45)
    fig.text(0.2 / w, 0.12 / h, f"Source: {source}", ha="left", va="bottom",
             fontsize=7, color=MUTED)
    return fig


def axes_in(fig, left, bottom, width, height):
    """Axes placed in inches, so the layout is final before any bar is drawn."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def style(ax, grid="x"):
    ax.tick_params(which="both", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    if grid:
        ax.grid(axis=grid, which="major")
        ax.set_axisbelow(True)


def bar_height(ax, pt=13.0, cap=0.6):
    """Bar thickness in data units for a given thickness in points (capped)."""
    h_in = ax.get_window_extent().height / ax.figure.dpi
    y0, y1 = ax.get_ylim()
    return min(cap, pt / 72 * abs(y1 - y0) / h_in)


def hbar(ax, y, end, height, color, base=0.0, r_pt=3.0, zorder=3):
    """Horizontal bar, square at the baseline and rounded at the data end.
    Built in display space, so it needs the final limits and layout."""
    tr = ax.transData
    r = r_pt * ax.figure.dpi / 72
    bx, ya = tr.transform((base, y - height / 2))
    ex, yb = tr.transform((end, y + height / 2))
    if abs(ex - bx) < 0.5:
        return
    s = 1.0 if ex > bx else -1.0
    rx = min(r, abs(ex - bx)) * s
    lo, hi = min(ya, yb), max(ya, yb)
    ry = min(r, (hi - lo) / 2)
    disp = [(bx, lo), (ex - rx, lo), (ex, lo), (ex, lo + ry), (ex, hi - ry), (ex, hi),
            (ex - rx, hi), (bx, hi), (bx, lo)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO,
             MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(tr.inverted().transform(disp), codes), facecolor=color,
                           edgecolor="none", lw=0, zorder=zorder))


def dot(ax, x, y, color, s=56, zorder=4):
    """Filled marker with a surface-coloured ring, so overlaps stay legible."""
    return ax.scatter(x, y, s=s, color=color, edgecolors=SURFACE, linewidths=1.5,
                      zorder=zorder)


def key_dot(color, label, face=None):
    return Line2D([], [], ls="", marker="o", markersize=7, label=label,
                  markerfacecolor=face or color,
                  markeredgecolor=color if face else SURFACE)


def key_bar(color, label):
    return Patch(facecolor=color, edgecolor="none", label=label)


def label(ax, text, xy, dx=6, dy=0, ha="left", va="center", size=8, color=INK2, **kw):
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha,
                       va=va, fontsize=size, color=color, **kw)


def f1_per_class(lopo):
    cm = np.asarray(lopo["confusion_matrix"], dtype=float)
    return {c: 2 * cm[i, i] / (cm[:, i].sum() + cm[i].sum()) for i, c in enumerate(lopo["labels"])}


def ratio_text(r):
    return f"{r:.0f}×" if r >= 10 else f"{r:.1f}×"


def num(v, spec):
    """Format a number with a true minus sign instead of a hyphen."""
    return format(v, spec).replace("-", "−")


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"[plot] {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------- Task 3.0
def fig_vocab(out):
    v = pd.read_csv(ROOT / "outputs/vocab_size_by_rank.csv").set_index("rank").loc[RANKS]
    ref = 23698
    fig = frame((10, 3.8), "Only genus gives a token-per-taxon model something to work with",
                "Distinct taxa per rank against scDifformer's 23,698-gene vocabulary (left), and how "
                "many taxa a sample actually carries (right).\nAt phylum a sample has a median of "
                "8 non-zero taxa, so a context model has almost nothing to attend over.",
                "outputs/vocab_size_by_rank.csv (52,826 PRIME samples; the API's /taxa/silva/list "
                "agrees at every rank)")

    # Log scale -> dots, not bars: bar length means nothing on a log axis.
    ax = axes_in(fig, 1.6, 0.6, 3.9, 1.8)
    style(ax, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(50, 4e5)
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(4), ["Phylum", "Order", "Genus", "scDifformer (genes)"])
    ax.set_xticks([100, 1000, 10000, 100000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    for i, val in enumerate(list(v["n_taxa_matrix"]) + [ref]):
        dot(ax, val, i, BLUE if i < 3 else MUTED, s=64)
        text = f"{val:,}" + (f"  ·  {ratio_text(ref / val)} smaller" if i < 3 else "  reference")
        label(ax, text, (val, i), dx=9, size=8.5)
    ax.set_title("Vocabulary size (log scale)", pad=8)

    ax = axes_in(fig, 6.8, 0.6, 2.8, 1.8)
    style(ax, grid="x")
    ax.spines["left"].set_visible(True)
    ax.set_xlim(0, 105)
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(3), ["Phylum", "Order", "Genus"])
    h = bar_height(ax)
    for i, m in enumerate(v["median_nonzero_taxa_per_sample"]):
        hbar(ax, i, m, h, BLUE)
        label(ax, f"{m:.0f}", (m, i), dx=5, size=8.5)
    ax.set_title("Median taxa present per sample", pad=8)
    save(fig, out / "fig1_vocab_by_rank.png")


# ---------------------------------------------------------------------------- Task 1
def fig_confound(out):
    prof = pd.read_csv(ROOT / "outputs/study_taxon_profile.csv")
    summ = json.load(open(ROOT / "outputs/study_taxon_profile_summary.json"))
    single = (prof["n_body_sites"] == 1).to_numpy()
    n1, n2 = int(single.sum()), int((~single).sum())
    suspect = prof["suspect_zero_firmicutes"].astype(bool).to_numpy()
    fig = frame((10.5, 4.4), "Single-site studies are not what drives the abundance extremes",
                f"Mean relative abundance per study, split by how many body sites the study sampled "
                f"({n1} of {len(prof)} sample only one); line = group mean.\nNo difference is "
                "significant for any of the three phyla the professor flagged.",
                "outputs/study_taxon_profile.csv, outputs/study_taxon_profile_summary.json "
                "(96 studies, 6 eligible body sites)")
    rng = np.random.default_rng(42)
    x = np.where(single, 0.0, 1.0) + rng.uniform(-0.17, 0.17, len(prof))
    for k, (key, name) in enumerate([("firmicutes", "Firmicutes"),
                                     ("proteobacteria", "Proteobacteria"),
                                     ("patescibacteria", "Patescibacteria")]):
        ax = axes_in(fig, 0.75 + k * 3.4, 1.0, 2.6, 2.0)
        style(ax, grid="y")
        ax.spines["bottom"].set_visible(True)
        y = prof[f"{key}_mean"].to_numpy()
        top = y.max()
        ax.set_xlim(-0.5, 1.8)
        ax.set_ylim(-0.04 * top, 1.08 * top)
        dot(ax, x[~suspect], y[~suspect], BLUE, s=26, zorder=3)
        dot(ax, x[suspect], y[suspect], ORANGE, s=34, zorder=4)
        for g, mask in [(0, single), (1, ~single)]:
            m = y[mask].mean()
            ax.plot([g - 0.26, g + 0.26], [m, m], color=INK, lw=1.8, solid_capstyle="round",
                    zorder=5)
            label(ax, f"{m:.1%}" if top > 0.05 else f"{m:.2%}", (g + 0.26, m), dx=4,
                  color=INK)
        ax.set_xticks([0, 1], [f"1 body site\n{n1} studies", f"≥2 body sites\n{n2} studies"])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0 if top > 0.05 else 1))
        t = summ["confound_tests"][key]
        ax.set_title(name, pad=20)
        ax.text(0, 1.03, f"ρ vs n sites {num(t['spearman_rho'], '+.2f')} "
                         f"(p {t['spearman_p']:.2f})  ·  "
                         f"Mann-Whitney p {t['mannwhitney_p']:.2f}",
                transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    fig.legend(handles=[key_dot(BLUE, "study"),
                        key_dot(ORANGE, "zero Firmicutes (suspect_zero_firmicutes)")],
               loc="lower right", bbox_to_anchor=(1 - 0.2 / 10.5, 0.04 / 4.4), ncol=2,
               handletextpad=0.3, columnspacing=1.4)
    save(fig, out / "fig2_confound_body_sites.png")


# ---------------------------------------------------------------------------- Task 2
COND = [("B_minus_unassigned", "B  −unassigned"),
        ("C_minus_unassigned_and_spurious", "C  −unassigned −spurious"),
        ("D_minus_spurious_only", "D  −spurious only")]
METRICS = [("lopo_balacc", "Δ LOPO balanced accuracy", "want ↑"),
           ("gap", "Δ gap (mixed − LOPO)", "want ↓"),
           ("study_control_acc", "Δ study-fingerprint control", "want ↓")]


def deltas(df, norm, metric):
    sub = df[df.normalization == norm].set_index("condition")
    return {c: sub.loc[c, metric] - sub.loc["A_baseline", metric] for c, _ in COND}


def signed(d):
    return "0.000" if abs(d) < 5e-4 else num(d, "+.3f")


def fig_ablation(out):
    tabs = {"Phylum": pd.read_csv(ROOT / "outputs_ablation/ablation_summary.csv"),
            "Genus": pd.read_csv(ROOT / "outputs_ablation_genus/ablation_summary.csv")}
    W, H = 10.5, 5.75
    fig = frame((W, H), "Deleting the unassigned bins is the only ablation that helps, and it "
                        "barely dents the gap",
                "Change against baseline A. The wanted pattern is LOPO up while the gap and the "
                "study control both fall; only B (blue) shows it, at both ranks.\nBars = raw "
                "counts (the pipeline default); rings = the same condition with relative "
                "abundance, which gives the same ordering.",
                "outputs_ablation/ablation_summary.csv, outputs_ablation_genus/ablation_summary.csv "
                "(92 held-out studies, 6 body sites)")
    lims = {}
    for m, _, _ in METRICS:
        vals = [d for df in tabs.values() for n in ("none", "relative")
                for d in deltas(df, n, m).values()] + [0.0]
        lo, hi = min(vals), max(vals)
        lims[m] = (lo - 0.45 * (hi - lo), hi + 0.45 * (hi - lo))
    lefts = [2.0, 4.85, 7.7]
    for r, (rank, df) in enumerate(tabs.items()):
        bottom = 3.0 if r == 0 else 0.95
        base = df[(df.normalization == "none") & (df.condition == "A_baseline")].iloc[0]
        fig.text(0.2 / W, (bottom + 1.3 + 0.1) / H, f"{rank} · {int(base.n_features):,} taxa",
                 fontsize=10, fontweight="semibold", color=INK, va="bottom")
        for c, (m, title, want) in enumerate(METRICS):
            ax = axes_in(fig, lefts[c], bottom, 2.45, 1.3)
            style(ax, grid="x")
            ax.set_xlim(*lims[m])
            ax.set_ylim(2.6, -0.6)
            ax.axvline(0, color=AXIS, lw=1.0, zorder=2)
            ax.set_yticks(range(3), [lab for _, lab in COND] if c == 0 else [])
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, "+.2f") if v else "0"))
            h = bar_height(ax)
            raw, rel = deltas(df, "none", m), deltas(df, "relative", m)
            for i, (cond, _) in enumerate(COND):
                d, dr = raw[cond], rel[cond]
                hbar(ax, i, d, h, BLUE if cond.startswith("B") else DEEMPH)
                ax.scatter(dr, i, s=30, facecolor=SURFACE, edgecolor=INK2, linewidths=1.1,
                           zorder=5)
                pos = d >= 0
                far = max(d, dr, 0.0) if pos else min(d, dr, 0.0)
                label(ax, signed(d), (far, i), dx=7 if pos else -7, ha="left" if pos else "right",
                      size=7.5)
            if r == 0:
                ax.set_title(f"{title}  ({want})", fontsize=9, pad=8)
            ax.text(0.98, 0.03, f"A = {base[m]:.3f}", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=7.5, color=MUTED)
    fig.legend(handles=[key_bar(BLUE, "B: the only condition with the wanted pattern"),
                        key_bar(DEEMPH, "C, D"),
                        key_dot(INK2, "relative-abundance arm", face=SURFACE)],
               loc="lower right", bbox_to_anchor=(1 - 0.2 / W, 0.28 / H), ncol=3,
               handletextpad=0.4, columnspacing=1.4)
    save(fig, out / "fig3_ablation_deltas.png")


def fig_removed(out):
    runs = [("Phylum", json.load(open(ROOT / "outputs_ablation/ablation_results.json")), BLUE),
            ("Genus", json.load(open(ROOT / "outputs_ablation_genus/ablation_results.json")), ORANGE)]
    fig = frame((8.8, 3.3), "At genus, the same feature sets are a far bigger intervention",
                "Share of all counts held by each removed set. At genus, 'unassigned' is mostly "
                "taxa named to family but not genus (~10% of reads),\nand 'spurious' includes 35 of "
                "the 50 most abundant genera, so conditions C and D test something else there.",
                "count_fraction and feature_sets in outputs_ablation*/ablation_results.json "
                "(eligible samples)")
    ax = axes_in(fig, 1.75, 0.55, 6.0, 1.5)
    style(ax, grid="x")
    ax.spines["left"].set_visible(True)
    ax.set_xlim(0, 0.82)
    ax.set_ylim(1.7, -0.7)
    ax.set_yticks([0, 1], ["Unassigned (;__)", "Spurious (ratio ≥ 5)"])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    h = bar_height(ax, pt=11, cap=0.32)
    gap = bar_height(ax, pt=1.5, cap=0.05)  # 2px surface gap between the paired bars
    for i, key in enumerate(["unassigned", "spurious"]):
        for j, (_, res, color) in enumerate(runs):
            y = i + (j - 0.5) * (h + gap)
            frac = res["count_fraction"][key]
            hbar(ax, y, frac, h, color)
            pct = f"{frac:.1%}" if frac >= 0.1 else f"{frac:.2%}"
            label(ax, f"{pct}  ·  {len(res['feature_sets'][key]):,} taxa", (frac, y), dx=5)
    ax.legend(handles=[key_bar(c, n) for n, _, c in runs], loc="upper right")
    save(fig, out / "fig4_ablation_removed_share.png")


# ---------------------------------------------------------------------------- Task 3
def fig_rank(out):
    rc = pd.read_csv(ROOT / "outputs/rank_comparison.csv")
    allf = rc[rc.variant == "all_features"].set_index("rank").loc[RANKS]
    mu = rc[rc.variant == "minus_unassigned"].set_index("rank").loc[RANKS]
    fig = frame((10.5, 4.4), "Finer resolution lifts body site about three times more than the "
                             "study fingerprint",
                "Left: honest LOPO, the mixed k-fold upper bound and the study-identification "
                "control by taxonomic rank (all features).\nRight: the gap between mixed and LOPO, "
                "with and without the unassigned (;__) columns.",
                "outputs/rank_comparison.csv (47,382 samples, 6 body sites; study control over "
                "87 studies)")
    ax = axes_in(fig, 0.65, 0.7, 4.2, 2.3)
    style(ax, grid="y")
    ax.spines["bottom"].set_visible(True)
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(range(3), [f"{r.capitalize()}\n{int(allf.loc[r, 'n_features']):,} taxa"
                             for r in RANKS])
    series = [("study_control_acc", "Study control", ORANGE),
              ("mixed_baseline", "Mixed k-fold", AQUA),
              ("lopo_balacc", "LOPO (honest)", BLUE)]
    for col, name, color in series:
        yv = allf[col].to_numpy()
        ax.plot(range(3), yv, color=color, lw=1.6, solid_capstyle="round", zorder=3)
        dot(ax, range(3), yv, color, s=48)
        label(ax, f"{name}  {yv[-1]:.3f}\n{yv[-1] - yv[0]:+.3f} vs phylum "
                  f"({yv[-1] / yv[0] - 1:+.0%})", (2, yv[-1]), dx=10)
    ax.legend(handles=[key_dot(c, n) for _, n, c in series], loc="upper left")
    ax.set_title("Score by rank", pad=8)

    ax = axes_in(fig, 7.6, 0.7, 2.6, 2.3)
    style(ax, grid="x")
    ax.set_xlim(0.13, 0.225)
    ax.set_ylim(2.6, -0.6)
    ax.set_yticks(range(3), [r.capitalize() for r in RANKS])
    for i, r in enumerate(RANKS):
        a, b = allf.loc[r, "gap"], mu.loc[r, "gap"]
        ax.plot([b, a], [i, i], color=AXIS, lw=1.4, zorder=2)
        dot(ax, a, i, MUTED)
        dot(ax, b, i, BLUE)
        label(ax, f"{b:.3f}", (b, i), dx=-8, ha="right")
        label(ax, f"{a:.3f}", (a, i), dx=8)
    ax.set_title("Gap: mixed − LOPO (lower is better)", pad=8)
    ax.legend(handles=[key_dot(MUTED, "all features"), key_dot(BLUE, "−unassigned (;__)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2)
    save(fig, out / "fig5_rank_comparison.png")


def fig_f1(out):
    f1 = {r: f1_per_class(json.load(open(ROOT / RANK_DIRS[r] / "metrics.json"))["lopo_honest"])
          for r in RANKS}
    classes = sorted(f1["genus"], key=lambda c: -f1["genus"][c])
    fig = frame((8.4, 4.7), "Every body site gains from resolution except LowerAirway",
                "Per-class LOPO F1 by taxonomic rank (raw counts, 6-class scheme). Urogenital and "
                "Nasal gain the most;\nLowerAirway is 0.00 at every rank, so its failure is "
                "biological, not a resolution problem.",
                "confusion matrices in outputs/, outputs_order/ and outputs_genus/ metrics.json")
    ax = axes_in(fig, 1.25, 0.6, 5.6, 3.0)
    style(ax, grid="x")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(len(classes) - 0.35, -0.65)
    ax.set_yticks(range(len(classes)), classes)
    # Dodge the three ranks vertically: at Gut and Oral the order and genus values are
    # 0.006 apart and would sit on top of each other.
    dodge = {"phylum": -0.25, "order": 0.0, "genus": 0.25}
    for i, c in enumerate(classes):
        vals = [f1[r][c] for r in RANKS]
        ys = [i + dodge[r] for r in RANKS]
        ax.plot(vals, ys, color=AXIS, lw=1.2, zorder=2)
        for r, v, yy in zip(RANKS, vals, ys):
            dot(ax, v, yy, RANK_RAMP[r], s=44)
        g, p = f1["genus"][c], f1["phylum"][c]
        text = "0.00 at every rank" if max(vals) == 0 else f"{g:.2f}  ({g - p:+.2f} vs phylum)"
        label(ax, text, (g, ys[-1]), dx=8)
    ax.legend(handles=[key_dot(RANK_RAMP[r], r.capitalize()) for r in RANKS], loc="lower right",
              ncol=3)
    ax.set_xlabel("LOPO F1")
    save(fig, out / "fig6_per_class_f1_by_rank.png")


def fig_genus(out):
    spg = pd.read_csv(ROOT / "outputs_genus/spurious_taxa_candidates.csv")
    n_genera = len(spg)
    groups = [("Prevotellaceae, the professor's example",
               ["g__Prevotella", "g__Prevotella_9", "g__Prevotella_7", "g__Alloprevotella"], True),
              ("Core gut genera flagged as spurious (ratio ≥ 5)",
               ["g__Campylobacter", "g__Parabacteroides", "g__Anaerostipes", "g__Fusobacterium",
                "g__Fusicatenibacter", "g__Blautia", "g__Coprococcus"], False)]
    rows, heads, y = [], [], 0.0
    for title, genera, show_values in groups:
        heads.append((y - 1.0, title))
        for g in genera:
            rows.append((g, spg[spg.taxon.str.endswith(";" + g)].iloc[0], y, show_values))
            y += 1
        y += 1.4
    W, H = 9.4, 5.9
    fig = frame((W, H), "Prevotella subgroups split into study markers and body-site markers",
                f"Permutation-importance rank among {n_genera:,} genera (log scale; 1 = most "
                "important) for predicting the study vs the body site.\nA bottom body-site rank is "
                "compatible with redundancy as well as irrelevance: genera this correlated share "
                "the signal.",
                "outputs_genus/spurious_taxa_candidates.csv (study_rank, bodysite_rank, "
                "prevalence)")
    ax = axes_in(fig, 2.0, 1.1, 5.9, 3.55)
    style(ax, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 14000)
    ax.set_ylim(y - 1.2, -1.6)
    ax.set_xticks([1, 10, 100, 1000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axvline(n_genera, color=AXIS, lw=1.0, zorder=1)
    label(ax, f"last rank ({n_genera:,})", (n_genera, -1.5), dx=-4, ha="right", va="bottom",
          size=7.5, color=MUTED)
    ax.set_yticks([r[2] for r in rows], [r[0].replace("g__", "") for r in rows],
                  fontstyle="italic")
    ytr = ax.get_yaxis_transform()
    for hy, title in heads:
        ax.text(-0.3, hy + 0.15, title, transform=ytr, fontsize=9, fontweight="semibold",
                color=INK, va="center")
    ax.text(1.03, -1.5, "prevalence", transform=ytr, fontsize=7.5, color=MUTED, va="bottom")
    for g, r, yy, show_values in rows:
        s_rank, b_rank = int(r.study_rank), int(r.bodysite_rank)
        ax.plot([s_rank, b_rank], [yy, yy], color=AXIS, lw=1.3, zorder=2)
        dot(ax, s_rank, yy, ORANGE)
        dot(ax, b_rank, yy, BLUE)
        ax.text(1.03, yy, f"{r.prevalence:.0%}", transform=ytr, fontsize=8, color=INK2,
                va="center")
        if show_values:
            label(ax, f"{s_rank}", (s_rank, yy), dx=0, dy=7, ha="center", va="bottom", size=7.5)
            zero = "  (zero)" if r.bodysite_perm_imp == 0 else ""
            label(ax, f"{b_rank}{zero}", (b_rank, yy), dx=0, dy=7, ha="center", va="bottom",
                  size=7.5)
    ax.set_xlabel(f"Rank among {n_genera:,} genera (log scale; 1 = most important)")
    ax.legend(handles=[key_dot(ORANGE, "rank for predicting the study"),
                       key_dot(BLUE, "rank for predicting the body site")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, out / "fig8_genus_study_vs_bodysite.png")


# ---------------------------------------------------------------------------- Task 4
def fig_tfidf(out):
    tf = pd.read_csv(ROOT / "outputs/tfidf_vs_permutation.csv")
    rho = spearmanr(tf["tfidf_mean"], tf["study_perm_imp"])[0]
    both = ["d__Bacteria;p__Firmicutes", "Unassigned;__", "d__Eukaryota;__",
            "d__Eukaryota;p__Cnidaria"]
    tfidf_only = ["d__Archaea;p__Halobacterota", "d__Archaea;p__Crenarchaeota",
                  "d__Bacteria;p__Methylomirabilota", "d__Bacteria;p__Thermotogota",
                  "d__Bacteria;p__Fibrobacterota"]
    model_only = ["d__Bacteria;p__Proteobacteria", "d__Bacteria;__"]
    W, H = 7.8, 7.6
    fig = frame((W, H), f"TF-IDF recovers most of the model's study ranking (ρ = {rho:.2f})",
                "Each dot is a phylum. x: TF-IDF rank (1 = most study-specific); y: permutation-"
                "importance rank for predicting\nthe study (1 = most important). The off-diagonal "
                "corners are where the two disagree, and where the new information is.",
                "outputs/tfidf_vs_permutation.csv (134 phyla, 96 studies)")
    ax = axes_in(fig, 0.9, 1.55, 5.4, 4.9)
    style(ax, grid="both")
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.set_xlim(-3, 141)
    ax.set_ylim(-3, 146)
    ticks = [1, 25, 50, 75, 100, 134]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.plot([1, 134], [1, 134], color=AXIS, lw=1.0, zorder=1)
    ax.text(136, 134, "equal\nrank", fontsize=7.5, color=MUTED, va="center")
    nd = tf["never_detected"].astype(bool)
    rest = tf[~tf.taxon.isin(both + tfidf_only + model_only) & ~nd]
    dot(ax, rest.tfidf_rank, rest.perm_rank, DEEMPH, s=26, zorder=3)
    pick = tf.set_index("taxon")
    for group, color in [(both, BLUE), (tfidf_only, ORANGE), (model_only, AQUA)]:
        dot(ax, pick.loc[group, "tfidf_rank"], pick.loc[group, "perm_rank"], color, s=58, zorder=5)
    tie = tf[nd].iloc[0]
    ax.scatter(tie.tfidf_rank, tie.perm_rank, s=95, facecolor=SURFACE, edgecolor=MUTED,
               linewidths=1.4, zorder=4)
    leader = dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=4)
    halo = dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none")

    def callout(text, xy, xytext, ha="left", va="center"):
        ax.annotate(text, xy, xytext=xytext, textcoords="data", ha=ha, va=va, fontsize=8,
                    color=INK2, arrowprops=leader, bbox=halo, zorder=6)

    def studies(taxa):
        n = pick.loc[taxa, "n_studies_present"].astype(int)
        return f"{n.min()}" if n.min() == n.max() else f"{n.min()}–{n.max()}"

    # Labels sit where there are no points: right of the bottom-left cluster, above the
    # zero-importance row, and in the empty lower-right corner.
    names = {"d__Bacteria;p__Firmicutes": "Firmicutes", "Unassigned;__": "Unassigned;__",
             "d__Eukaryota;__": "d__Eukaryota;__",
             "d__Eukaryota;p__Cnidaria": "Cnidaria (seen in SABS-KR-2023)"}
    for taxon, ly in zip(both, [1, 7, 13, 19]):
        callout(names[taxon], (pick.loc[taxon, "tfidf_rank"], pick.loc[taxon, "perm_rank"]),
                (30, ly))
    cluster = tfidf_only[:3]
    callout("Halobacterota · Crenarchaeota · Methylomirabilota\n"
            f"in {studies(cluster)} studies at ~0 abundance",
            (pick.loc[cluster, "tfidf_rank"].max(), pick.loc[cluster, "perm_rank"].mean()),
            (40, 139))
    pair = tfidf_only[3:]
    callout(f"Thermotogota · Fibrobacterota\nin {studies(pair)} studies",
            (pick.loc[pair, "tfidf_rank"].min(), pick.loc[pair, "perm_rank"].mean()), (6, 76))
    for taxon in model_only:
        ax.annotate("", (pick.loc[taxon, "tfidf_rank"], pick.loc[taxon, "perm_rank"]),
                    xytext=(117, 31), textcoords="data", arrowprops=leader, zorder=5)
    ax.text(121, 32, f"Proteobacteria, d__Bacteria;__\nin all {studies(model_only)} studies → "
            "IDF = 0:\nTF-IDF cannot see them", ha="right", va="bottom", fontsize=8,
            color=INK2, bbox=halo, zorder=6)
    ax.text(124, 80, f"{int(nd.sum())} never-detected phyla,\ntied in both rankings",
            ha="right", va="top", fontsize=8, color=INK2, bbox=halo, zorder=6)
    n_zero = int((tf["study_perm_imp"] == 0).sum())
    ax.text(3, 89.5, f"{n_zero} phyla with zero study importance\nshare rank "
            f"{int(tie.perm_rank)}: the row of dots", fontsize=7.5, color=MUTED, va="bottom",
            bbox=halo, zorder=6)
    ax.set_xlabel("TF-IDF rank (1 = most study-specific)")
    ax.set_ylabel("Study permutation-importance rank (1 = most important)")
    ax.legend(handles=[key_dot(BLUE, "flagged by both"),
                       key_dot(ORANGE, "TF-IDF only: rare environmental phyla"),
                       key_dot(AQUA, "model only: present in every study"),
                       key_dot(DEEMPH, "other phyla"),
                       key_dot(MUTED, "never detected (tied)", face=SURFACE)],
              loc="upper left", bbox_to_anchor=(-0.02, -0.1), ncol=2, columnspacing=1.6)
    save(fig, out / "fig7_tfidf_vs_permutation.png")


# ---------------------------------------------------------------------------- checks
def fig_checks(out):
    lk = json.load(open(ROOT / "outputs_leakage_test/leakage_test.json"))
    sc = pd.read_csv(ROOT / "outputs_site_scheme/site_scheme_comparison.csv").set_index("scheme")
    W, H = 10.5, 3.8
    fig = frame((W, H), "Two earlier checks still hold after the re-run in the current environment",
                "Left: grouping LOPO by the old accession proxy leaks same-study samples into "
                "training and inflates the score.\nRight: recarving the body-site classes "
                "redistributes the same signal; every scheme sits at about 3× chance.",
                "outputs_leakage_test/leakage_test.json, "
                "outputs_site_scheme/site_scheme_comparison.csv")
    grp = {g["grouping"]: g for g in lk["lopo_by_grouping"]}
    real, proxy = grp["A_real_bioproject"], grp["B_accession_proxy"]
    ax = axes_in(fig, 1.55, 0.95, 2.55, 1.4)
    style(ax, grid="x")
    ax.spines["left"].set_visible(True)
    ax.set_xlim(0, 0.7)
    ax.set_ylim(1.6, -0.6)
    ax.set_yticks([0, 1], [f"Real BioProject\n{real['n_groups_total']} groups",
                           f"Accession proxy\n{proxy['n_groups_total']} groups"])
    h = bar_height(ax)
    hbar(ax, 0, real["pooled_balanced_accuracy"], h, BLUE)
    hbar(ax, 1, proxy["pooled_balanced_accuracy"], h, DEEMPH)
    label(ax, f"{real['pooled_balanced_accuracy']:.3f}", (real["pooled_balanced_accuracy"], 0))
    label(ax, f"{proxy['pooled_balanced_accuracy']:.3f}  "
              f"({lk['delta_balanced_accuracy_proxy_minus_real']:+.3f})",
          (proxy["pooled_balanced_accuracy"], 1))
    fr = lk["fragmentation"]
    ax.text(0, -0.3, f"{fr['pct_real_studies_fragmented']:.0f}% of real studies "
                      f"({fr['n_real_studies_split_into_multiple_proxies']} of "
                      f"{fr['n_real_studies']}) are split across proxy groups",
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_title("LOPO balanced accuracy by grouping", pad=8)

    ax = axes_in(fig, 7.2, 0.95, 2.3, 1.4)
    style(ax, grid="x")
    ax.spines["left"].set_visible(True)
    ax.set_xlim(0, 3.7)
    ax.set_ylim(2.6, -0.6)
    rows = [("S7_split", "7 classes · airway split"),
            ("S6_throat_oral", "6 classes · Throat→Oral (current)"),
            ("S5_merged_back", "4 classes · Nasal→Skin, Lower→Oral")]
    ax.set_yticks(range(3), [lab for _, lab in rows])
    ax.axvline(1, color=AXIS, lw=1.0, zorder=2)
    h = bar_height(ax)
    for i, (key, _) in enumerate(rows):
        ratio, acc = sc.loc[key, "ratio_to_chance"], sc.loc[key, "lopo_balanced_accuracy"]
        hbar(ax, i, ratio, h, BLUE if key == "S6_throat_oral" else DEEMPH)
        label(ax, f"{ratio:.2f}×  ({acc:.3f})", (ratio, i))
    ax.set_xticks([0, 1, 2, 3], ["0×", "1× (chance)", "2×", "3×"])
    ax.set_title("LOPO balanced accuracy ÷ chance", pad=8)
    save(fig, out / "fig9_leakage_and_schemes.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "figures"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for make in (fig_vocab, fig_confound, fig_ablation, fig_removed, fig_rank, fig_f1,
                 fig_tfidf, fig_genus, fig_checks):
        make(out)


if __name__ == "__main__":
    main()
