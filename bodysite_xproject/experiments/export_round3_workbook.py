"""Workbook for the 22/09 meeting action items: phylum rankings (TF-IDF vs permutation
importance) and the low-quality studies (zero Firmicutes / >40% unassigned reads).

Reads only saved artifacts:
    outputs/tfidf_vs_permutation.csv       (tfidf_study_features.py)
    outputs_lowq/tfidf_vs_permutation.csv  (study_feature_importance.py, then
                                            tfidf_study_features.py, both with
                                            --exclude-low-quality --out-dir ./outputs_lowq)
    outputs/low_quality_studies.csv        (low_quality_studies.py)
    outputs/read_assignment_by_study.csv   (low_quality_studies.py)
    outputs/low_quality_reference.json     (low_quality_studies.py; the "gut in the other
                                            studies" reference row)
    outputs/mean_abundance_by_study.csv, outputs/study_names.csv (mean_abundance_by_study.py)
    outputs/variance_by_taxon.csv          (variance_by_taxon.py; eta^2 of body site, round 5)
Writes:
    outputs/round3/phyla_rankings_and_study_quality.xlsx

Audit fixes (08/10): ranks are average ranks shown with their .5 (they used to be truncated);
the Disagreements tab is the top 10 by rank gap computed from the data (it used to be a
hand-picked list); a new tab recomputes the Top 25 without the low-quality studies, because
with them the TF-IDF top is driven by the 4 studies with zero Firmicutes; "mean relative
abundance" is labelled as a per-sample mean, which differs from the pooled read shares of the
read-assignment tabs.

Run from bodysite_xproject/:
    python experiments/export_round3_workbook.py
"""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "round3" / "phyla_rankings_and_study_quality.xlsx"

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="DDE5F0")
NOTE_FONT = Font(name=FONT, size=9, italic=True, color="555555")
THIN = Side(style="thin", color="BBBBBB")
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)

N_STUDIES = 96
N_PERM_STUDIES = 87          # studies with >= 40 samples (study_feature_importance.py)
N_DISAGREE = 10              # rows of the Disagreements tab
F, B, A = ("d__Bacteria;p__Firmicutes", "d__Bacteria;p__Bacteroidota",
           "d__Bacteria;p__Actinobacteriota")


def rank_value(v):
    """Average ranks: write 86 as 86 and 126.5 as 126.5."""
    v = float(v)
    return int(v) if v.is_integer() else v


def pretty(taxon):
    """'d__Bacteria;p__Firmicutes' -> ('Firmicutes', 'Bacteria')."""
    domain = taxon.split(";")[0].replace("d__", "") if taxon.startswith("d__") else "-"
    if taxon == "Unassigned;__":
        return "Unassigned (no domain)", "-"
    if taxon.endswith(";__"):
        return f"{domain}, unclassified at phylum", domain
    return taxon.split("p__")[-1], domain


def header(ws, row, labels, widths=None):
    for j, lab in enumerate(labels, start=1):
        c = ws.cell(row=row, column=j, value=lab)
        c.font = Font(name=FONT, bold=True, size=10)
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = BOX
    ws.row_dimensions[row].height = 32
    if widths:
        for j, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w


def body(ws, row, values, fmts):
    for j, (v, f) in enumerate(zip(values, fmts), start=1):
        c = ws.cell(row=row, column=j, value=v)
        c.font = Font(name=FONT, size=10)
        c.border = BOX
        if f:
            c.number_format = f
        if j > 2:
            c.alignment = Alignment(horizontal="center")


def note(ws, row, text, ncols):
    ws.cell(row=row, column=1, value=text).font = NOTE_FONT
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[row].height = 30


VAR_SHEET = "Variance by project"
VAR_FIRST, VAR_LAST = 4, 3 + 134          # data rows of the variance sheet (one per phylum)


def var_lookup(row, col):
    """Live lookup of a column of the variance sheet, keyed on the SILVA name in column L."""
    rng = f"'{VAR_SHEET}'!${col}${VAR_FIRST}:${col}${VAR_LAST}"
    key = f"'{VAR_SHEET}'!$A${VAR_FIRST}:$A${VAR_LAST}"
    return f"=INDEX({rng},MATCH($L{row},{key},0))"


def ranking_sheet(ws, df, title, ncols_note=10):
    """Rank table. Mean rank, rank gap and the variance columns are live formulas."""
    labels = ["#", "Phylum", "Domain", "TF-IDF rank\n(1-134)",
              "Permutation-importance\nrank (1-134)", "Mean of the\ntwo ranks",
              "Rank gap\n(|TF-IDF - perm.|)", f"Studies present\n(of {N_STUDIES})",
              "Prevalence\n(% samples)", "Mean relative\nabundance\n(per-sample mean)",
              "Variance of mean\nrel. abundance\nacross projects", "SILVA name"]
    ws.cell(row=1, column=1, value=title).font = Font(name=FONT, bold=True, size=12)
    header(ws, 3, labels, [5, 30, 11, 12, 18, 12, 14, 14, 12, 15, 16, 34])
    ws.row_dimensions[3].height = 44
    for i, r in enumerate(df.itertuples(index=False), start=1):
        row = 3 + i
        name, domain = pretty(r.taxon)
        body(ws, row, [i, name, domain, rank_value(r.tfidf_rank), rank_value(r.perm_rank),
                       f"=AVERAGE(D{row},E{row})", f"=ABS(D{row}-E{row})",
                       int(r.n_studies_present), float(r.prevalence),
                       float(r.mean_rel_abundance), var_lookup(row, "C"), r.taxon],
             [None, None, None, None, None, None, None, "0", "0.0%", "0.000%", "0.00E+00",
              None])
        ws.cell(row=row, column=12).font = Font(name=FONT, size=9, color="777777")
    ws.freeze_panes = "C4"
    return 3 + len(df)


def variance_sheet(wb, means, names, definition_note, eta, cv_note):
    """One row per phylum, one column per study (mean relative abundance in that study).
    Variance, SD, mean, CV, range, the two ranks and the number of studies where the phylum
    appears are formulas over the study columns, so the numbers recompute if a study column
    is removed. The two eta^2 columns are values (outputs/variance_by_taxon.csv): they come
    from (study, body site) means, which are not in this sheet."""
    ws = wb.create_sheet(VAR_SHEET)
    ws.cell(row=1, column=1, value="Mean relative abundance of each phylum in each project "
            "(per-sample mean), and its variance across the 96 projects").font = \
        Font(name=FONT, bold=True, size=12)
    fixed = ["SILVA name", "Phylum", "Variance across\nprojects", "SD across\nprojects",
             "Mean of the\nproject means", f"Projects where\npresent (of {N_STUDIES})",
             "Coefficient of\nvariation\n(SD / mean)", "Range\n(max - min)",
             "Rank by\nvariance", "Rank by\nCV",
             "Share of variance\nexplained by\nbody site (\u03b7\u00b2)",
             "Same, without\nlow-quality\nstudies"]
    studies = list(means.columns)
    labels = fixed + [names.loc[s, "project_name"] for s in studies]
    header(ws, 3, labels, [34, 28, 14, 12, 13, 14, 13, 12, 10, 10, 16, 14] + [11] * len(studies))
    ws.row_dimensions[3].height = 58
    for j, s in enumerate(studies, start=len(fixed) + 1):           # BioProject above
        c = ws.cell(row=2, column=j, value=s)
        c.font = Font(name=FONT, size=8, color="777777")
        c.alignment = Alignment(horizontal="center")
    first = get_column_letter(len(fixed) + 1)
    last = get_column_letter(len(fixed) + len(studies))

    def whole(letter):
        return f"${letter}${VAR_FIRST}:${letter}${VAR_LAST}"

    order = means.var(axis=1).sort_values(ascending=False).index    # highest variance first
    for i, taxon in enumerate(order):
        row = VAR_FIRST + i
        span = f"{first}{row}:{last}{row}"
        e_all, e_good = eta.loc[taxon, "eta2_body_site"], eta.loc[taxon, "eta2_body_site_no_lowq"]
        values = [taxon, pretty(taxon)[0], f"=VAR({span})", f"=STDEV({span})",
                  f"=AVERAGE({span})", f'=COUNTIF({span},">0")',
                  f'=IF(E{row}=0,"",D{row}/E{row})', f"=MAX({span})-MIN({span})",
                  f"=RANK(C{row},{whole('C')})", f'=IF(G{row}="","",RANK(G{row},{whole("G")}))',
                  float(e_all) if pd.notna(e_all) else "",
                  float(e_good) if pd.notna(e_good) else ""]
        values += [float(v) for v in means.loc[taxon, studies]]
        fmts = [None, None, "0.00E+00", "0.000%", "0.000%", "0", "0.00", "0.000%", "0", "0",
                "0.00", "0.00"] + ["0.000%"] * len(studies)
        body(ws, row, values, fmts)
    ws.freeze_panes = ws.cell(row=VAR_FIRST, column=len(fixed) + 1)
    ws.auto_filter.ref = f"A3:{last}{VAR_FIRST + len(order) - 1}"
    nrow = VAR_FIRST + len(order) + 1
    note(ws, nrow,
         "Each study column is the mean relative abundance of the phylum over that project's "
         "modelled samples (6 body sites). Variance and SD are the sample variance and sample "
         "SD across the 96 projects (Excel VAR / STDEV). Rows are sorted by variance. Source: "
         "outputs/mean_abundance_by_study.csv (experiments/mean_abundance_by_study.py). "
         + definition_note, 12)
    ws.row_dimensions[nrow].height = 58
    note(ws, nrow + 1, cv_note, 12)
    ws.row_dimensions[nrow + 1].height = 100
    return ws


def lowq_sheet(wb, tf_all, tf_lq, main_top, n_lq, n_perm_lq):
    """Top 25 by both methods with the low-quality studies removed, next to the ranks with
    every study. A second block lists the main Top 25 phyla that drop out."""
    ws = wb.create_sheet("Top 25 without low-quality", index=1)
    ws.cell(row=1, column=1, value=f"Top 25 phyla by both methods, recomputed WITHOUT the "
            f"low-quality studies (TF-IDF on {n_lq} studies; permutation importance on the "
            f"{n_perm_lq} of them with >= 40 samples)").font = Font(name=FONT, bold=True,
                                                                    size=12)
    labels = ["#", "Phylum", "Domain", f"TF-IDF rank\n({n_lq} studies)",
              f"Permutation\nrank\n({n_perm_lq} studies)", "Mean of the\ntwo ranks",
              "Rank gap", f"Studies present\n(of {n_lq})",
              f"TF-IDF rank\nwith all {N_STUDIES}\nstudies", "Permutation\nrank with\nall studies",
              "Position in\n'Top 25 (both\nmethods)'", "SILVA name"]
    header(ws, 3, labels, [5, 30, 11, 12, 13, 12, 10, 14, 13, 13, 13, 34])
    ws.row_dimensions[3].height = 58
    pos = {t: i for i, t in enumerate(main_top.taxon, start=1)}
    a = tf_all.set_index("taxon")
    fmts = [None] * 7 + ["0"] + [None] * 4

    def write(row, i, r):
        name, domain = pretty(r.taxon)
        body(ws, row, [i, name, domain, rank_value(r.tfidf_rank), rank_value(r.perm_rank),
                       f"=AVERAGE(D{row},E{row})", f"=ABS(D{row}-E{row})",
                       int(r.n_studies_present), rank_value(a.loc[r.taxon, "tfidf_rank"]),
                       rank_value(a.loc[r.taxon, "perm_rank"]), pos.get(r.taxon, "-"), r.taxon],
             fmts)
        ws.cell(row=row, column=12).font = Font(name=FONT, size=9, color="777777")

    top = tf_lq.assign(c=(tf_lq.tfidf_rank + tf_lq.perm_rank) / 2).sort_values(
        ["c", "perm_rank"]).head(25)
    for i, r in enumerate(top.itertuples(index=False), start=1):
        write(3 + i, i, r)
    row = 3 + len(top) + 2
    ws.cell(row=row, column=2, value="In 'Top 25 (both methods)' but not in this list").font = \
        Font(name=FONT, bold=True, size=10)
    gone = tf_lq.set_index("taxon").loc[[t for t in main_top.taxon if t not in set(top.taxon)]]
    for r in gone.reset_index().itertuples(index=False):
        row += 1
        write(row, None, r)
    ws.freeze_panes = "C4"
    note(ws, row + 2,
         "Why this tab: with every study, Firmicutes, Bacteroidota and Actinobacteriota are "
         f"present in 92 of {N_STUDIES} studies; the 4 missing are low-quality studies with zero "
         "Firmicutes. That gives them a small but nonzero IDF, and their large abundance lifts "
         "them to TF-IDF ranks 1, 3 and 4. Without the low-quality studies they are present in "
         "every study, their IDF is 0, and they tie at the bottom of the TF-IDF ranking (like "
         "Proteobacteria with every study). The permutation model was also refitted without "
         "these studies. Studies removed: the 'Low-quality studies' tab (more than 40% of reads "
         "not assigned to a phylum, or zero Firmicutes). Source: outputs_lowq/"
         "tfidf_vs_permutation.csv.", 12)
    ws.row_dimensions[row + 2].height = 70
    return top


# Read-assignment tables. Every % is a share of ALL reads of the study (reads summed over its
# samples), computed by formula from the read-count columns on the right of the sheet.
READ_COLS = [  # (key, header, width, number format, value source or formula over keys)
    ("project", "BioProject", 14, None, "project"),
    ("name", "Study", 15, None, "name"),
    ("sites", "Body sites (samples)", 22, None, "body_sites"),
    ("region", "Variable\nregion", 9, None, "region"),
    ("instr", "Instrument", 20, None, "instrument"),
    ("n", "Samples", 9, "0", "n"),
    ("total", "Total reads", 13, "#,##0", "total_reads"),
    ("p_un", "Completely\nunassigned\n(no domain)", 12, "0.0%", "={un}/{total}"),
    ("p_bac0", "Bacteria,\nno phylum", 11, "0.0%", "={bac0}/{total}"),
    ("p_euk0", "Eukaryota,\nno phylum", 11, "0.0%", "={euk0}/{total}"),
    ("p_arc0", "Archaea,\nno phylum", 10, "0.0%", "={arc0}/{total}"),
    ("p_not", "NOT assigned\nto a phylum\n(total)", 12, "0.0%", "=SUM({un}:{arc0})/{total}"),
    ("p_ok", "Assigned to\na phylum", 11, "0.0%", "=SUM({bacP}:{eukP})/{total}"),
    ("p_eukP", "of which:\neukaryotic\nphyla", 11, "0.0%", "={eukP}/{total}"),
    ("p_firm", "Firmicutes", 11, "0.0%", "={firm}/{total}"),
    ("p_bact", "Bacteroidota", 12, "0.0%", "={bact}/{total}"),
    ("p_prot", "Proteobacteria", 13, "0.0%", "={prot}/{total}"),
    ("f_zero", "Zero\nFirmicutes?", 11, None, '=IF({firm}=0,"Yes","No")'),
    ("f_un", "Completely\nunassigned\n> cutoff?", 12, None, '=IF({p_un}>$G$2,"Yes","No")'),
    ("f_not", "Not assigned\nto a phylum\n> cutoff?", 12, None, '=IF({p_not}>$G$2,"Yes","No")'),
    ("un", "Reads:\ncompletely\nunassigned", 13, "#,##0", "reads_unassigned_no_domain"),
    ("bac0", "Reads:\nBacteria,\nno phylum", 12, "#,##0", "reads_bacteria_no_phylum"),
    ("euk0", "Reads:\nEukaryota,\nno phylum", 12, "#,##0", "reads_eukaryota_no_phylum"),
    ("arc0", "Reads:\nArchaea,\nno phylum", 11, "#,##0", "reads_archaea_no_phylum"),
    ("bacP", "Reads:\nbacterial\nphyla", 13, "#,##0", "reads_assigned_bacteria"),
    ("arcP", "Reads:\narchaeal\nphyla", 11, "#,##0", "reads_assigned_archaea"),
    ("eukP", "Reads:\neukaryotic\nphyla", 12, "#,##0", "reads_assigned_eukaryota"),
    ("firm", "Reads:\nFirmicutes", 12, "#,##0", "reads_firmicutes"),
    ("bact", "Reads:\nBacteroidota", 12, "#,##0", "reads_bacteroidota"),
    ("prot", "Reads:\nProteobacteria", 13, "#,##0", "reads_proteobacteria"),
    ("check", "Groups add\nup to total?", 11, None, '=IF(SUM({un}:{eukP})={total},"OK","Mismatch")'),
    ("top4", "Largest components (share of all reads)", 70, None, "top4"),
]
READ_LETTER = {k: get_column_letter(i) for i, (k, *_rest) in enumerate(READ_COLS, start=1)}


def read_sheet(wb, title_sheet, df, title, gut_ref=None):
    ws = wb.create_sheet(title_sheet)
    ws.cell(row=1, column=1, value=title).font = Font(name=FONT, bold=True, size=12)
    ws.cell(row=2, column=6, value="Test cutoff:").font = Font(name=FONT, size=9, bold=True)
    cut = ws.cell(row=2, column=7, value=0.70)
    cut.number_format = "0%"
    cut.font = Font(name=FONT, size=9, color="0000FF")
    cut.comment = Comment("Example cutoff (70%) for a possible exclusion test; no filter has "
                          "been decided. The flag columns apply it to two definitions of "
                          "unassigned. Edit to re-flag.", "Vinicius")
    header(ws, 3, [h for _, h, *_r in READ_COLS], [w for _, _, w, *_r in READ_COLS])
    ws.row_dimensions[3].height = 58
    for i, r in enumerate(df.itertuples(index=False)):
        row = 4 + i
        cell = {k: f"{L}{row}" for k, L in READ_LETTER.items()}
        values, fmts = [], []
        for key, _, _, fmt, src in READ_COLS:
            if src.startswith("="):
                v = src.format(**cell)
            else:
                v = getattr(r, src)
                v = v.replace("|", ", ") if key == "sites" else v
                v = int(v) if fmt in ("0", "#,##0") else v
            values.append(v)
            fmts.append(fmt)
        body(ws, row, values, fmts)
    last = 3 + len(df)
    ws.auto_filter.ref = f"A3:{READ_LETTER['top4']}{last}"
    ws.freeze_panes = "C4"
    nxt = last + 2
    if gut_ref is not None:
        ws.cell(row=nxt, column=2, value="Reference: gut samples in all other studies").font = \
            Font(name=FONT, size=10, italic=True)
        for key, v in [("p_un", gut_ref["unassigned_no_domain"]),
                       ("p_not", gut_ref["not_assigned_to_phylum"]),
                       ("p_firm", gut_ref["firmicutes"]), ("p_bact", gut_ref["bacteroidota"]),
                       ("p_prot", gut_ref["proteobacteria"])]:
            c = ws[f"{READ_LETTER[key]}{nxt}"]
            c.value = v
            c.number_format = "0.0%"
            c.font = Font(name=FONT, size=10, italic=True, color="0000FF")
            c.alignment = Alignment(horizontal="center")
        nxt += 2
    note(ws, nxt, "Every percentage is a share of ALL reads of the study (reads summed over its "
         "modelled samples, divided by the study total), computed from the read-count columns "
         "on the right. 'Completely unassigned' = no domain ('Unassigned;__'). 'No phylum' = "
         "the domain is known but the phylum is not. 'NOT assigned to a phylum' adds those four "
         "groups. Example: PRJNA1078153 has 729,981 completely unassigned reads out of 1,067,328 "
         "= 68.4%. MILKM-RU-2024 (breast milk) also has zero Firmicutes but is not modelled, "
         "because milk is not one of the 6 eligible body sites.", 16)
    ws.row_dimensions[nxt].height = 58
    return ws


def main():
    tf = pd.read_csv(ROOT / "outputs" / "tfidf_vs_permutation.csv")
    tf["combined"] = (tf.tfidf_rank + tf.perm_rank) / 2
    lq = pd.read_csv(ROOT / "outputs" / "low_quality_studies.csv")
    ra = pd.read_csv(ROOT / "outputs" / "read_assignment_by_study.csv")
    gut_ref = json.loads((ROOT / "outputs" / "low_quality_reference.json").read_text())[
        "gut_other_studies"]
    means = pd.read_csv(ROOT / "outputs" / "mean_abundance_by_study.csv", index_col=0)
    vt = pd.read_csv(ROOT / "outputs" / "variance_by_taxon.csv")   # variance_by_taxon.py
    eta = vt[vt.level == "phylum"].set_index("taxon")
    assert set(eta.index) == set(means.index), "variance_by_taxon.csv is out of date"
    names = pd.read_csv(ROOT / "outputs" / "study_names.csv", index_col=0)
    tf_lq = pd.read_csv(ROOT / "outputs_lowq" / "tfidf_vs_permutation.csv")
    assert len(means) == 134 and set(tf.taxon) == set(means.index), "taxa mismatch"
    assert set(tf_lq.taxon) == set(tf.taxon), "taxa mismatch (outputs_lowq)"
    n_lq = N_STUDIES - len(lq)
    n_perm_lq = N_PERM_STUDIES - int((lq.n >= 40).sum())
    assert tf_lq.n_studies_present.max() == n_lq, "outputs_lowq is not the low-quality run"

    # The TF-IDF caveat in the text states these facts; check them so it cannot go stale.
    t = tf.set_index("taxon")
    zero_f = set(lq.project[lq.reads_firmicutes == 0])
    assert len(zero_f) == 4
    for taxon in (F, B, A):
        assert set(means.columns[means.loc[taxon] == 0]) == zero_f, taxon
    assert [t.loc[x, "tfidf_rank"] for x in (F, B, A)] == [1, 3, 4]
    assert (tf_lq.set_index("taxon").loc[[F, B, A], "n_studies_present"] == n_lq).all()

    # per-sample mean vs pooled reads, with a worked example from the data
    ex = ra.set_index("project").loc["PRJNA1078153"]
    definition_note = (
        "Definition: relative abundance is computed per sample (reads of the phylum / all reads "
        "of the sample) and then averaged over the project's samples, so every sample weighs "
        "the same. The read-assignment tabs instead pool the project's reads (reads of the "
        "phylum summed over its samples / all its reads), which gives deeper samples more "
        f"weight. The two can differ: Firmicutes in {ex['name']} is "
        f"{means.loc[F, 'PRJNA1078153']:.1%} here and {ex.reads_firmicutes / ex.total_reads:.1%} "
        "in 'Low-quality studies'.")

    wb = Workbook()

    # 1) top 25 by the mean of the two ranks (phyla that BOTH methods rank highly)
    ws = wb.active
    ws.title = "Top 25 (both methods)"
    top = tf.sort_values(["combined", "perm_rank"]).head(25)
    last = ranking_sheet(ws, top, "Top 25 phyla for identifying the study, ranked by the "
                                  "mean of the TF-IDF rank and the permutation-importance rank")
    note(ws, last + 2, "Rank 1 = most study-specific (TF-IDF) / most important for the "
         "study classifier (permutation importance), out of 134 phyla. Small rank gap = the "
         "two methods agree. Phyla the two methods DISAGREE on (e.g. Proteobacteria) do not "
         "reach this list by construction; see the 'Disagreements' tab. Caution: Firmicutes, "
         "Bacteroidota and Actinobacteriota rank high on TF-IDF only because the 4 low-quality "
         "studies with zero Firmicutes lack them; 'Top 25 without low-quality' recomputes this "
         "list without the low-quality studies.", 10)
    ws.row_dimensions[last + 2].height = 58

    # 1b) the same list without the low-quality studies
    top_lq = lowq_sheet(wb, tf, tf_lq, top, n_lq, n_perm_lq)

    # 2) the disagreements: top N by rank gap, with a plain-language reason
    ws = wb.create_sheet("Disagreements")
    ws.cell(row=1, column=1, value=f"The {N_DISAGREE} phyla where the two methods disagree most "
            "(largest rank gap)").font = Font(name=FONT, bold=True, size=12)
    labels = ["Phylum", "TF-IDF rank", "Permutation\nrank", "Rank gap", "Permutation\nimportance",
              f"Studies present\n(of {N_STUDIES})", "Mean relative\nabundance\n(per-sample mean)",
              "Pattern", "Why"]
    header(ws, 3, labels, [30, 11, 12, 10, 13, 14, 15, 13, 70])
    ws.row_dimensions[3].height = 44
    zero = tf[tf.study_perm_imp == 0]
    zero_rank = float(zero.perm_rank.iloc[0])
    why_model = (f"Present in all {N_STUDIES} studies, so its IDF (and TF-IDF) is 0 by "
                 "construction. The study signal is in HOW MUCH of it there is, which the "
                 "classifier sees and TF-IDF cannot.")
    dis = tf[tf.n_studies_present > 0].assign(gap=(tf.tfidf_rank - tf.perm_rank).abs())
    dis = dis.sort_values("gap", ascending=False).head(N_DISAGREE)
    for row, r in enumerate(dis.itertuples(index=False), start=4):
        if r.perm_rank < r.tfidf_rank:
            pattern = "Model only"
            why = why_model if r.n_studies_present == N_STUDIES else (
                "Present in most studies, so TF-IDF ranks it low; the classifier uses how much "
                "of it there is.")
        else:
            pattern = "TF-IDF only"
            if r.study_perm_imp == 0:
                imp = (f"its permutation importance is exactly 0, so it shares rank "
                       f"{zero_rank:g} with the other {len(zero) - 1} zero-importance phyla")
            elif r.study_perm_imp < 0:
                imp = ("its permutation importance is slightly below 0 (noise: shuffling it "
                       "does not hurt the classifier)")
            else:
                imp = "its permutation importance is small"
            rare = " at near-zero abundance" if r.mean_rel_abundance < 1e-4 else ""
            why = (f"Present in {int(r.n_studies_present)} of {N_STUDIES} studies{rare}. TF-IDF "
                   f"rewards rarity, but the reads are too few for the classifier to use: {imp}.")
        body(ws, row, [pretty(r.taxon)[0], rank_value(r.tfidf_rank), rank_value(r.perm_rank),
                       f"=ABS(B{row}-C{row})", float(r.study_perm_imp),
                       int(r.n_studies_present), float(r.mean_rel_abundance), pattern, why],
             [None, None, None, None, "0.00000", "0", "0.000%", None, None])
        ws.cell(row=row, column=9).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row].height = 42
    note(ws, 4 + len(dis) + 1,
         f"Rank {zero_rank:g} is not a position: it is the average rank shared by the "
         f"{len(zero)} phyla whose permutation importance is exactly 0, so for those the gap "
         "partly reflects the tie. Never-detected phyla are left out. The gap for every phylum "
         "is in 'All 134 phyla' (sort by the rank-gap column).", 9)
    ws.row_dimensions[4 + len(dis) + 1].height = 44

    # 3) all 134, sortable
    ws = wb.create_sheet("All 134 phyla")
    all_sorted = tf.sort_values(["perm_rank", "tfidf_rank"])
    last = ranking_sheet(ws, all_sorted, "All 134 phyla (sorted by permutation-importance "
                                         "rank; use the filter arrows to re-sort)")
    ws.auto_filter.ref = f"A3:L{last}"

    # 3b) variance of the mean relative abundance across projects (06/10 meeting), with the
    # CV, range and the body-site share (round 5). The numbers in the note come from the data.
    mu, sd = means.mean(axis=1), means.std(axis=1)
    cv = (sd / mu).where(mu > 0)
    un = "Unassigned;__"
    top5 = means.var(axis=1).sort_values(ascending=False).head(5).index
    others = cv[top5.drop(un)]
    rare_top = cv[(means > 0).sum(axis=1) >= 10].sort_values(ascending=False).head(2)
    act = eta.loc[A]
    cv_note = (
        "Why the CV: the variance grows with abundance, so the most abundant phyla always top "
        "the variance ranking. The coefficient of variation (SD / mean) compares phyla of "
        f"different sizes. Among the {len(top5)} phyla with the largest variance, Unassigned "
        f"has by far the largest CV ({cv[un]:.2f}: mean {mu[un]:.1%}, SD {sd[un]:.1%}; the other "
        f"four are {others.min():.2f}-{others.max():.2f}): it is near zero in most projects and "
        "very high in a few. Over all phyla, rare phyla seen in few projects have even larger "
        "CVs (e.g. "
        + ", ".join(f"{pretty(t)[0]} {c:.1f} in {int((means.loc[t] > 0).sum())} projects"
                    for t, c in rare_top.items())
        + "). Body-site share (\u03b7\u00b2): the share of the variation among (project, body "
        "site) mean abundances that body site explains (SS between sites / SS total, one value "
        "per pair with >= 5 samples, unweighted); the rest is project-to-project variation "
        "within a body site. It is computed on (project, body site) means, not on the project "
        "means of this sheet, which mix sites. Actinobacteriota: \u03b7\u00b2 = "
        f"{act.eta2_body_site:.2f} (median {act.median_Skin:.0%} in skin vs {act.median_Gut:.0%} "
        "in gut), so body site explains part of its variation, but most of it is between "
        "projects within the same body site. Source: outputs/variance_by_taxon.csv "
        "(experiments/variance_by_taxon.py).")
    variance_sheet(wb, means, names, definition_note, eta, cv_note)

    # 4) low-quality studies, and 4b) read assignment for every study
    read_sheet(wb, "Low-quality studies", lq,
               "Low-quality studies: share of ALL reads that were assigned or not assigned "
               "(samples used in modelling, 6 body sites)", gut_ref=gut_ref)
    read_sheet(wb, "Read assignment, all studies", ra,
               "Read assignment for every modelled study (96), as a share of ALL reads; "
               "sorted by completely unassigned reads")

    # 5) notes
    rho = spearmanr(tf.tfidf_mean, tf.study_perm_imp)[0]
    rho_lq = spearmanr(tf_lq.tfidf_mean, tf_lq.study_perm_imp)[0]
    tf0 = tf[tf.tfidf_mean == 0]
    everywhere = tf[tf.n_studies_present == N_STUDIES].taxon
    n_nd = int(tf.never_detected.sum())
    assert len(tf0) == n_nd + len(everywhere)
    gone = [pretty(x)[0] for x in top.taxon if x not in set(top_lq.taxon)]
    ws = wb.create_sheet("Notes")
    lines = [
        ("What the two rankings measure", True),
        ("TF-IDF rank: each study is treated as a document and each phylum as a word. TF = mean "
         "relative abundance of the phylum in the study; IDF = log(number of studies / studies "
         "where the phylum is detected). A phylum scores high when it is abundant in a few "
         "studies and absent from most. No model is trained. Computed by "
         "experiments/tfidf_study_features.py.", False),
        ("Caveat: IDF is 0 only for a phylum detected in every study. A very abundant phylum "
         "missing from just a few studies gets a small but nonzero IDF, and its large abundance "
         f"lifts it to the top. With all {N_STUDIES} studies this is what puts Firmicutes, "
         "Bacteroidota and Actinobacteriota at TF-IDF ranks 1, 3 and 4: each is missing only "
         "from the 4 low-quality studies with zero Firmicutes. Without the low-quality studies "
         "they are present everywhere and tie at the bottom of the TF-IDF ranking. Tab 'Top 25 "
         f"without low-quality' shows the list without them; leaving it: {', '.join(gone)}.",
         False),
        ("Permutation-importance rank: how much the accuracy of the study classifier (a random "
         "forest, 200 trees, balanced class weights, on raw read counts, predicting which study "
         "a sample came from) drops when that phylum's values are shuffled. The classifier is "
         f"trained on the {N_PERM_STUDIES} studies with >= 40 samples (stratified 75% / 25% "
         "split); importance is the mean accuracy drop over 5 shuffles on 5,000 held-out "
         f"samples. TF-IDF and the other columns use all {N_STUDIES} studies. Computed by "
         "experiments/study_feature_importance.py.", False),
        (f"Agreement between the two: Spearman rho = {rho:.2f} over all 134 phyla (computed on "
         f"the raw scores in outputs/tfidf_vs_permutation.csv); {rho_lq:.2f} without the "
         "low-quality studies.", False),
        ("Ties: ranks are average ranks, so tied phyla share the mean of their positions and "
         f"some ranks end in .5 (Spearman's convention). {len(zero)} phyla have zero permutation "
         f"importance and share rank {zero_rank:g}. {len(tf0)} phyla have a TF-IDF of 0 and "
         f"share rank {float(tf0.tfidf_rank.iloc[0]):g}: the {n_nd} never detected in the "
         f"modelled samples, plus {' and '.join(pretty(x)[0] for x in everywhere)}, which are "
         f"detected in all {N_STUDIES} studies (IDF = 0). Until 08/10 these ranks were "
         "truncated (126.5 was shown as 126).", False),
        ("Two definitions of relative abundance", True),
        ("'Mean relative abundance' (ranking tabs, Disagreements) and the 'Variance by project' "
         "tab use the per-sample mean. " + definition_note, False),
        ("Variance of mean relative abundance across projects", True),
        ("For each phylum, its mean relative abundance is computed within each of the 96 "
         "projects; the variance is then taken across those 96 project means (sample variance). "
         "The 'Variance by project' tab holds the full phylum x project table, and the ranking "
         "tabs look the variance up from it. A related table in the round-4 protocol analysis "
         "(outputs/phylum_spread_vs_importance.csv) uses only the 87 projects with >= 40 "
         "samples, so its SDs differ slightly.", False),
        ("The tab also has the coefficient of variation (SD / mean), the range (max - min), the "
         "rank of each phylum by variance and by CV (formulas), and the share of the variation "
         "explained by body site (\u03b7\u00b2, values from outputs/variance_by_taxon.csv). The "
         "variance grows with abundance, so abundant phyla always top the variance ranking; the "
         "CV compares phyla of different sizes. The note under the tab gives the numbers.",
         False),
        ("Read assignment (tabs 'Low-quality studies' and 'Read assignment, all studies')", True),
        ("Shares of ALL reads in each study: reads are summed over the study's samples and "
         "divided by the study's total. Completely unassigned = no domain; 'no phylum' = domain "
         "known, phylum not; 'assigned to a phylum' is split by domain, so off-target eukaryotic "
         "phyla (e.g. Cnidaria) are visible. The flag columns mark the studies above an example "
         "cutoff (70%, editable in cell G2) for a possible exclusion test, under both "
         "'completely unassigned' and 'not assigned to a phylum', since the two definitions "
         "would exclude different studies. No filter has been decided.", False),
        ("Source files", True),
        ("outputs/tfidf_vs_permutation.csv (134 phyla, 96 studies); "
         "outputs_lowq/tfidf_vs_permutation.csv (the same without the low-quality studies); "
         "outputs/low_quality_studies.csv and outputs/read_assignment_by_study.csv "
         "(experiments/low_quality_studies.py); outputs/mean_abundance_by_study.csv.", False),
    ]
    ws.column_dimensions["A"].width = 110
    for i, (text, bold) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        c.font = Font(name=FONT, size=10, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"[save] {OUT}")


if __name__ == "__main__":
    main()
