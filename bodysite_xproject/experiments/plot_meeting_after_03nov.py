"""Figures (matplotlib) and the Gmail-ready email for the meeting after 03/11.

Reads the CSVs written by experiments/export_meeting_after_03nov.py (run that first), so every
number in the figures and in the email text comes from the saved result files.

Writes:
    outputs/meeting_after_03nov/figures/fig1_latent.png ... fig7_errors_by_term.png
    email_after_03nov_gmail.html   open in a browser, select all, copy, paste into the Gmail message;
                                   the figures are embedded in the file (base64), so they paste with it

Run from bodysite_xproject/:
    python experiments/export_meeting_after_03nov.py
    python experiments/plot_meeting_after_03nov.py
"""
import base64
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path("outputs/meeting_after_03nov")
FIG = DATA / "figures"
EMAIL = Path("email_after_03nov_gmail.html")

COL = {"A": "#2a78d6", "M0": "#eb6834", "M2": "#1baf7a", "M0_z8": "#6250d6"}
NAME = {"A": "A: raw genus + forest", "M0": "M0: autoencoder", "M2": "M2: autoencoder + study",
        "M0_z8": "M0, latent 8"}
CLS_COL = {"Gut": "#2a78d6", "Oral": "#eb6834", "Skin": "#1baf7a", "Urogenital": "#eda100",
           "Nasal": "#e87ba4", "LowerAirway": "#008300"}
SHORT = {"Europe and Northern America": "Europe & N. America",
         "Eastern and South-Eastern Asia": "E. & SE Asia", "Central and Southern Asia": "C. & S. Asia",
         "Australia/New Zealand": "Australia/NZ", "Latin America and the Caribbean": "Latin America",
         "Northern Africa and Western Asia": "N. Africa & W. Asia", "oralcavity": "oral cavity"}
INK, MUTED, GRID = "#1f1f1f", "#5f5e5a", "#e6e5e1"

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


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure 1
def fig_latent(lat):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    panels = [("Compendium", "lopo", ["M0", "M2"], "Compendium: accuracy on unseen projects"),
              ("Compendium", "study_control", ["M0", "M2"], "Compendium: study fingerprint"),
              ("PRIME", "lopo", ["M2"], "PRIME: accuracy on unseen studies (M2)"),
              ("PRIME", "study_control", ["M2"], "PRIME: study fingerprint (M2)")]
    for ax, (db, metric, models, title) in zip(axes.flat, panels):
        d = lat[lat.database == db]
        ref = d[d.model == "A"].iloc[0][metric]
        sizes = sorted(d.dropna(subset=["latent"]).latent.astype(int).unique())
        if db == "PRIME":
            sizes = [s for s in sizes if s in (8, 16, 32)]
        pos = {s: i for i, s in enumerate(sizes)}
        for m in models:
            r = d[(d.model == m) & d.latent.notna()].copy()
            r["latent"] = r.latent.astype(int)
            r = r[r.latent.isin(sizes)].sort_values("latent")
            x = [pos[s] for s in r.latent]
            ax.errorbar(x, r[metric], yerr=r[metric + "_sd"], color=COL[m], marker="o", ms=6,
                        lw=2, capsize=3, label=NAME[m], mec="white", mew=1)
        ax.axhline(ref, color=MUTED, ls="--", lw=1.2, label="A: raw genus + forest")
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlim(-0.3, len(sizes) - 0.7)
        ax.set_xlabel("latent size")
        ax.set_ylabel("balanced accuracy (higher is better)" if metric == "lopo"
                      else "study control accuracy (lower is better)")
        ax.set_title(title)
        grid(ax)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig1_latent.png")


# ---------------------------------------------------------------- figures 2 and 4
def dot_panel(ax, pc, db, models, metric, title, invert=True):
    base = pc[(pc.database == db) & (pc.model == "A")].sort_values("n_samples", ascending=False)
    classes = list(base["class"])
    labels = [f"{short(c)} ({n})" for c, n in zip(base["class"], base.n_studies)]
    k = len(models)
    for i, c in enumerate(classes):
        v = pc[(pc.database == db) & (pc["class"] == c) & pc.model.isin(models)][metric]
        ax.plot([v.min(), v.max()], [i, i], color=GRID, lw=7, solid_capstyle="round", zorder=1)
        for j, m in enumerate(models):
            val = pc[(pc.database == db) & (pc["class"] == c) & (pc.model == m)][metric].iloc[0]
            ax.scatter(val, i + (j - (k - 1) / 2) * 0.18, s=38, color=COL[m], edgecolor="white",
                       linewidth=0.8, zorder=3, label=NAME[m] if i == 0 else None)
    ax.set_yticks(range(len(classes)), labels)
    if invert:  # a shared y axis is inverted once, by the first panel
        ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(metric)
    ax.set_title(title)
    grid(ax, "x")


def fig_recall(pc):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, (db, t) in zip(axes, [("PRIME", "PRIME (body site)"),
                                  ("curatedMetagenomicData", "curatedMetagenomicData (body site)"),
                                  ("Compendium", "Compendium (world region)")]):
        dot_panel(ax, pc, db, ["A", "M0", "M2"], "recall", t)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig2_recall_per_class.png")


def fig_latent8(pc):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    dot_panel(axes[0], pc, "Compendium", ["A", "M0", "M0_z8"], "recall", "Recall (share of the region found)")
    dot_panel(axes[1], pc, "Compendium", ["A", "M0", "M0_z8"], "precision",
              "Precision (share of the predictions that are right)", invert=False)
    axes[1].tick_params(labelleft=False)
    h, lab = axes[0].get_legend_handles_labels()
    lab = [x.replace("M0: autoencoder", "M0, latent 32") for x in lab]
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig4_compendium_latent8.png")


# ---------------------------------------------------------------- figure 3
def fig_confusion(cm, pc):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [6, 3, 7]})
    for ax, db in zip(axes, ["PRIME", "curatedMetagenomicData", "Compendium"]):
        order = list(pc[(pc.database == db) & (pc.model == "A")].sort_values("n_samples", ascending=False)["class"])
        m = cm[cm.database == db].pivot(index="true", columns="predicted", values="share").reindex(index=order, columns=order).fillna(0)
        ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(order)):
            for j in range(len(order)):
                v = m.values[i, j]
                if v >= 0.01:
                    ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.5 else INK)
        lab = [short(c) for c in order]
        ax.set_xticks(range(len(order)), lab, rotation=40, ha="right")
        ax.set_yticks(range(len(order)), lab)
        ax.set_xlabel("predicted as")
        ax.set_ylabel("true class")
        ax.set_title(db)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "fig3_confusion_raw_genus.png")


# ---------------------------------------------------------------- figures 5 and 6
def delta_panel(ax, labels, vals, lo, hi, filled, title, xlabel, invert=True):
    y = np.arange(len(labels))
    for i in y:
        if np.isnan(vals[i]):
            ax.text(0, i, "  not run", va="center", color=MUTED, fontsize=9)
            continue
        if lo is not None and not np.isnan(lo[i]):
            ax.plot([lo[i], hi[i]], [i, i], color=INK, lw=1.4, zorder=2)
        ax.scatter(vals[i], i, s=46, zorder=3, color=INK if filled[i] else "white", edgecolor=INK, linewidth=1.6)
        ax.annotate(f"{vals[i]:+.3f}".replace("-", "−"), (vals[i], i), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, labels)
    if invert:
        ax.invert_yaxis()
    ax.margins(x=0.12)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    grid(ax, "x")


def legend_helps(fig):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=INK, ms=7, label="helps by the rule fixed before running"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.6, ms=7, label="no clear effect")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))


def fig_features(fs):
    fs = fs.sort_values("delta_balacc6", ascending=False)
    lab = [f"{l} ({n:,})" for l, n in zip(fs.label, fs.n_features)]
    filled = list(fs.verdict == "helps")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    delta_panel(axes[0], lab, fs.delta_balacc6.values, fs.boot6_low.values, fs.boot6_high.values, filled,
                "Change in accuracy on unseen studies", "Δ LOPO balanced accuracy (bars: 95% interval over studies)")
    delta_panel(axes[1], lab, fs.delta_study_control.astype(float).values, None, None, filled,
                "Change in study fingerprint", "Δ study control (lower is better)", invert=False)
    legend_helps(fig)
    fig.tight_layout()
    save(fig, "fig5_feature_selection.png")


def fig_round7(r7):
    methods = ["Masking, M0", "Masking, M2", "3 SD outlier filter (raw genus)"]
    dbs = ["PRIME", "Compendium", "curatedMetagenomicData"]
    rows = [r7[(r7.method == m) & (r7.database == d)].iloc[0] for m in methods for d in dbs]
    lab = [f"{r.method} · {r.database}" for r in rows]
    filled = [str(r.verdict).startswith("helps") for r in rows]
    v1 = np.array([r.delta_lopo for r in rows])
    s1 = np.array([r.lopo_sd for r in rows])
    v2 = np.array([r.delta_study_control for r in rows])
    s2 = np.array([r.study_control_sd for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    delta_panel(axes[0], lab, v1, v1 - s1, v1 + s1, filled, "Change in accuracy on unseen studies",
                "Δ LOPO balanced accuracy (bars: ± 1 SD over seeds)")
    delta_panel(axes[1], lab, v2, v2 - s2, v2 + s2, filled, "Change in study fingerprint",
                "Δ study control (lower is better)", invert=False)
    for ax in axes:
        for k in (2.5, 5.5):
            ax.axhline(k, color=GRID, lw=1)
    legend_helps(fig)
    fig.tight_layout()
    save(fig, "fig6_masking_filter.png")


# ---------------------------------------------------------------- figure 7
def fig_terms(t):
    t = t.sort_values(["class", "samples"], ascending=[True, False])
    cls = ["Gut", "Oral", "Skin", "Urogenital", "Nasal", "LowerAirway"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    lab = [f"{r.term} ({r.samples})" for r in t.itertuples()]
    y = np.arange(len(t))
    left = np.zeros(len(t))
    for c in cls:
        v = t[f"to_{c}"].fillna(0).values
        ax.barh(y, v, left=left, color=CLS_COL[c], edgecolor="white", linewidth=1.5, height=0.7, label=c)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 0.08:
                ax.text(l + w / 2, i, f"{w * 100:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.set_yticks(y, lab)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("share of the term's samples predicted as each body site")
    n_la = (t["class"] == "LowerAirway").sum()
    ax.axhline(n_la - 0.5, color=INK, lw=1)
    ax.text(1.01, (n_la - 1) / 2, "true class:\nLowerAirway", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=MUTED)
    ax.text(1.01, n_la + (len(t) - n_la - 1) / 2, "true class:\nNasal", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=MUTED)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.45, 1.13))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    save(fig, "fig7_errors_by_term.png")


# ---------------------------------------------------------------- email
def f3(v):
    return f"{v:.3f}"


def s3(v):
    return f"{v:+.3f}".replace("-", "−")


def pct(v):
    return f"{v * 100:.0f}%"


def img(name, alt):
    b = base64.b64encode((FIG / name).read_bytes()).decode()
    return (f'<p style="margin:8px 0 4px 0;"><img src="data:image/png;base64,{b}" alt="{alt}" width="680" '
            f'style="width:680px;max-width:100%;height:auto;display:block;border:0;"></p>')


GALLERY = Path("apresentacao_reuniao")
FIGS = [
    ("fig1_latent.png", "01_latent_size.png", "1. Autoencoder latent size",
     "Accuracy on unseen projects (left) and study fingerprint (right) against latent size, Compendium (top) and PRIME (bottom). "
     "Mean of 5 seeds, bars ± 1 SD; dashed line = raw genus with the same forest. PRIME was run at 8, 16 and 32 only."),
    ("fig2_recall_per_class.png", "02_recall_per_class.png", "2. Recall per class, three databases",
     "Share of each class predicted correctly, for raw genus (A), M0 and M2. Mean of 5 seeds. Classes ordered by size; number of studies in brackets."),
    ("fig3_confusion_raw_genus.png", "03_confusion_raw_genus.png", "3. Where each class goes (raw genus)",
     "Confusion matrices: rows = true class, each row sums to 100%; the diagonal is the recall. Summed over 5 seeds."),
    ("fig4_compendium_latent8.png", "04_compendium_latent8.png", "4. What latent 8 changes on the Compendium",
     "Recall and precision per region for raw genus, M0 at latent 32 and M0 at latent 8. Mean of 5 seeds."),
    ("fig5_feature_selection.png", "05_feature_selection.png", "5. Feature selection",
     "Paired change against raw genus, mean of 5 seeds (genera kept in brackets); bars = 95% interval over held-out studies. Filled = helps by the fixed rule."),
    ("fig6_masking_filter.png", "06_masking_and_outlier_filter.png", "6. Masking and the 3 SD outlier filter",
     "Paired change against the same model without the method, mean of 5 seeds, bars ± 1 SD. Compendium = world region, not on the same scale as the body-site databases."),
    ("fig7_errors_by_term.png", "07_prime_errors_by_sample_type.png", "7. PRIME errors by sample type (additional)",
     "What raw genus predicts for each LowerAirway and Nasal sample term; each bar sums to 100% (number of samples in brackets)."),
]


def gallery(ov):
    """Copy every figure to an easy-to-find folder and write a page to show them in the meeting."""
    import shutil
    GALLERY.mkdir(exist_ok=True)
    for src, dst, _, _ in FIGS:
        shutil.copyfile(FIG / src, GALLERY / dst)
    rows = []
    for db, models in (("PRIME", ["A", "M0", "M2"]), ("curatedMetagenomicData", ["A", "M0", "M2"]),
                       ("Compendium", ["A", "M0", "M2", "M0_z8", "M2_z8"])):
        for m in models:
            r = ov[(ov.database == db) & (ov.model == m)].iloc[0]
            b4 = "" if pd.isna(r.balanced_accuracy_4) else f3(r.balanced_accuracy_4)
            rows.append(f"<tr><td>{db}</td><td>{r.model_label}</td><td class=n>{f3(r.balanced_accuracy)}</td>"
                        f"<td class=n>{b4}</td><td class=n>{f3(r.macro_f1)}</td><td class=n>{f3(r.micro_f1)}</td></tr>")
    nav = " · ".join(f'<a href="#f{i}">{t.split(". ", 1)[1]}</a>' for i, (_, _, t, _) in enumerate(FIGS, 1))
    figs = "\n".join(
        f'<section id="f{i}"><h2>{t}</h2><img src="{dst}" alt="{t}"><p>{c}</p></section>'
        for i, (_, dst, t, c) in enumerate(FIGS, 1))
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figures: results after 03/11</title>
<style>
body {{ font-family: Arial, Helvetica, sans-serif; color: #222; background: #fff; margin: 0 auto; max-width: 1000px; padding: 16px; line-height: 1.45; }}
nav {{ font-size: 14px; margin: 0 0 16px; }} a {{ color: #1a5fb4; }}
section {{ margin: 0 0 40px; }} h2 {{ font-size: 18px; margin: 0 0 8px; }}
img {{ width: 100%; height: auto; border: 1px solid #eee; }} p {{ font-size: 13px; color: #555; margin: 6px 0 0; }}
table {{ border-collapse: collapse; font-size: 14px; }} td, th {{ padding: 4px 10px; border-bottom: 1px solid #ddd; text-align: left; }}
th {{ border-bottom: 2px solid #999; }} .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style></head><body>
<h1 style="font-size:22px;">Results after the 03/11 meeting: all figures</h1>
<nav>{nav} · <a href="#t1">Summary metrics table</a></nav>
{figs}
<section id="t1"><h2>Summary metrics on the held-out studies</h2>
<table><tr><th>Database</th><th>Model</th><th class=n>Balanced acc.</th><th class=n>Balanced acc., 4 classes</th><th class=n>Macro-F1</th><th class=n>Micro-F1</th></tr>
{"".join(rows)}</table>
<p>Mean of 5 seeds. Micro-F1 equals plain accuracy. The 4-class column (Gut, Oral, Skin, Urogenital) exists only for PRIME.</p></section>
</body></html>
"""
    (GALLERY / "index.html").write_text(page, encoding="utf-8")


def email(lat, ov, pc, cm, fs, r7, paired, lp):
    P = 'style="margin:0 0 12px 0;"'
    H = 'style="margin:20px 0 6px 0;font-size:15px;"'
    CAP = 'style="margin:0 0 14px 0;font-size:12px;color:#5f6368;"'
    LI = 'style="margin:0 0 6px 0;"'

    def L(db, m, z, col):
        r = lat[(lat.database == db) & (lat.model == m)]
        r = r[r.latent.isna()] if z is None else r[r.latent == z]
        return r.iloc[0][col]

    def PC(db, m, c, col):
        return pc[(pc.database == db) & (pc.model == m) & (pc["class"] == c)].iloc[0][col]

    def CM(db, t, p):
        return cm[(cm.database == db) & (cm["true"] == t) & (cm.predicted == p)].iloc[0].share

    def FS(arm):
        return fs[fs.arm == arm].iloc[0]

    def R7(db, m):
        return r7[(r7.database == db) & (r7.method == m)].iloc[0]

    def pct1(v):
        return f"{v * 100:.1f}%"

    seeds_z8 = lp[(lp.database == "Compendium") & (lp.comparison == "M0_z8_minus_M0") & (lp.metric == "lopo_balacc")].iloc[0].seeds_in_favour
    p20, ent = FS("prev20"), FS("abund_entry")
    rem = pd.read_csv(Path("outputs/round7/prime/filter_removed.csv"))
    rm_pct = 100 * rem.removed.sum() / rem.scored.sum()
    filt = [R7(db, "3 SD outlier filter (raw genus)").delta_lopo for db in ("PRIME", "Compendium", "curatedMetagenomicData")]

    body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Email: results after the 03/11 meeting (to paste into Gmail)</title>
</head>
<body style="margin:24px;background:#ffffff;">
<!-- Subject: Results for the 03/11 action items -->
<!-- Open this file in a browser, select all (Ctrl+A), copy (Ctrl+C) and paste into the Gmail message. -->
<div style="font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.5;color:#222222;max-width:720px;">

<p {P}>Hi Professor Rosen,</p>

<p {P}>Ahead of our meeting, here is a short summary of the action items from November 3. I have the detailed figures for each item ready to show during the meeting. Two numbers appear below: <b>accuracy on unseen studies</b> (higher is better) and the <b>study fingerprint</b>, how well a forest can guess the study a sample came from (lower is better). Every comparison uses the same 5 seeds.</p>

<p {P}>Three models appear below. All of them end in the same random forest; what changes is what the forest receives:</p>
<ul style="margin:0 0 12px 0;padding-left:20px;">
<li {LI}><b>A, raw genus</b> (the baseline): the genus counts go straight into the forest.</li>
<li {LI}><b>M0, plain autoencoder:</b> a neural network learns to compress each sample's genus profile into a few numbers (the <i>latent</i>, 32 by default) and rebuild the profile from them. The forest is trained on those numbers. It never sees the study.</li>
<li {LI}><b>M2, study-aware autoencoder:</b> the same network, but the part that rebuilds the profile is also told which study the sample came from. The latent then does not need to carry study-specific detail, which is meant to push the study signal out of it.</li>
</ul>

<p {H}><b>1. A smaller autoencoder latent works better</b></p>
<p {P}>On the Compendium, shrinking the latent from 32 to 8 helps both autoencoders. The plain autoencoder (M0) goes from {f3(L("Compendium", "M0", 32, "lopo"))} to {f3(L("Compendium", "M0", 8, "lopo"))} in accuracy (higher in {seeds_z8} of 5 seeds; raw genus {f3(L("Compendium", "A", None, "lopo"))}), and its study fingerprint falls from {f3(L("Compendium", "M0", 32, "study_control"))} to {f3(L("Compendium", "M0", 8, "study_control"))}. The study-aware autoencoder (M2) gives the lowest fingerprint, falling from {f3(L("Compendium", "M2", 32, "study_control"))} to {f3(L("Compendium", "M2", 8, "study_control"))} (raw genus {f3(L("Compendium", "A", None, "study_control"))}), with accuracy back at the raw-genus level ({f3(L("Compendium", "M2", 8, "lopo"))}). On PRIME I ran M2 at latent 8: it keeps accuracy at the raw-genus level ({f3(L("PRIME", "M2", 8, "lopo"))} vs {f3(L("PRIME", "A", None, "lopo"))}) and lowers the fingerprint from {f3(L("PRIME", "A", None, "study_control"))} to {f3(L("PRIME", "M2", 8, "study_control"))}. It is the first setting that removes a large part of the fingerprint without losing accuracy.</p>
{img("fig1_latent.png", "Accuracy and study fingerprint against latent size")}
<p {CAP}>Figure 1. Accuracy on unseen projects (left) and study fingerprint (right) against latent size. Orange = M0 (plain autoencoder), green = M2 (study-aware autoencoder), dashed line = raw genus (A).</p>

<p {H}><b>2. The weak point: the largest class absorbs the small ones</b></p>
<p {P}>The per-class metrics show the same pattern in all three databases. On PRIME, LowerAirway is never predicted correctly and Nasal has a recall of {f3(PC("PRIME", "A", "Nasal", "recall"))}; on curatedMetagenomicData {pct1(CM("curatedMetagenomicData", "skin", "stool"))} of skin samples are called stool; on the Compendium {pct1(CM("Compendium", "Eastern and South-Eastern Asia", "Europe and Northern America"))} of East Asian samples are called Europe/North America. Neither autoencoder fixes this; they move the errors rather than remove them. On PRIME, M2 finds more Nasal samples (recall {f3(PC("PRIME", "A", "Nasal", "recall"))} → {f3(PC("PRIME", "M2", "Nasal", "recall"))}) but loses Urogenital and Skin samples; on curatedMetagenomicData both M0 and M2 lose skin samples to stool. The latent 8 gain on the Compendium comes from predicting the minority regions more often (higher recall, lower precision).</p>
{img("fig2_recall_per_class.png", "Recall per class for A, M0 and M2 on three databases")}
<p {CAP}>Figure 2. Recall per class (share of each class predicted correctly) for raw genus (A), the plain autoencoder (M0) and the study-aware autoencoder (M2).</p>

<p {H}><b>3. Feature selection, masking and the outlier filter do not remove study signal</b></p>
<p {P}>Keeping the {int(p20.n_features)} genera seen in at least 20 studies raises accuracy slightly ({s3(p20.delta_balacc6)}) but also the fingerprint ({s3(p20.delta_study_control)}); the 0.01% cutoff applied to each sample lowers the fingerprint ({s3(ent.delta_study_control)}) with no clear accuracy gain. Masking 15% of the taxa helps the Compendium ({s3(R7("Compendium", "Masking, M0").delta_lopo)}) and curatedMetagenomicData ({s3(R7("curatedMetagenomicData", "Masking, M0").delta_lopo)}), not PRIME, and raises the fingerprint everywhere. The 3 SD filter from scDifformer (a quality-control step; it removes {rm_pct:.1f}% of PRIME samples) changes accuracy by less than 0.005 on every database.</p>
{img("fig6_masking_filter.png", "Change from masking and from the outlier filter on three databases")}
<p {CAP}>Figure 3. Change from masking and from the 3 SD filter, against the same model without them.</p>

<p {P}>I would like to discuss the next steps with you in the meeting.</p>

<p style="margin:0 0 0 0;">Best,<br>Vinícius</p>

</div>
</body>
</html>
"""
    EMAIL.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    lat = pd.read_csv(DATA / "latent.csv")
    ov = pd.read_csv(DATA / "overall.csv")
    pc = pd.read_csv(DATA / "per_class.csv")
    cm = pd.read_csv(DATA / "confusion.csv")
    fs = pd.read_csv(DATA / "feature_selection.csv")
    r7 = pd.read_csv(DATA / "round7.csv")
    terms = pd.read_csv(DATA / "errors_by_term.csv")
    paired = pd.read_csv(DATA / "paired.csv")
    lp = pd.read_csv(DATA / "latent_paired.csv")
    fig_latent(lat)
    fig_recall(pc)
    fig_confusion(cm, pc)
    fig_latent8(pc)
    fig_features(fs)
    fig_round7(r7)
    fig_terms(terms)
    email(lat, ov, pc, cm, fs, r7, paired, lp)
    gallery(ov)
    print("figures in", FIG, "and", GALLERY, "; email in", EMAIL, f"({EMAIL.stat().st_size / 1e6:.1f} MB)")
