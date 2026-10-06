"""Workbook for the 22/09 meeting action items: phylum rankings (TF-IDF vs permutation
importance) and the low-quality studies (zero Firmicutes / >40% unassigned reads).

Reads only saved artifacts:
    outputs/tfidf_vs_permutation.csv   (tfidf_study_features.py)
    outputs/low_quality_studies.csv    (low_quality_studies.py)
    outputs/low_quality_reference.json (low_quality_studies.py; the "gut in the other
                                        studies" reference row)
Writes:
    outputs/round3/phyla_rankings_and_study_quality.xlsx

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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "round3" / "phyla_rankings_and_study_quality.xlsx"

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="DDE5F0")
NOTE_FONT = Font(name=FONT, size=9, italic=True, color="555555")
THIN = Side(style="thin", color="BBBBBB")
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)

MODEL_ONLY = ["d__Bacteria;p__Proteobacteria", "d__Bacteria;__"]
TFIDF_ONLY = ["d__Archaea;p__Halobacterota", "d__Archaea;p__Crenarchaeota",
              "d__Bacteria;p__Methylomirabilota", "d__Bacteria;p__Thermotogota",
              "d__Bacteria;p__Fibrobacterota"]
N_STUDIES = 96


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
              "Prevalence\n(% samples)", "Mean relative\nabundance",
              "Variance of mean\nrel. abundance\nacross projects", "SILVA name"]
    ws.cell(row=1, column=1, value=title).font = Font(name=FONT, bold=True, size=12)
    header(ws, 3, labels, [5, 30, 11, 12, 18, 12, 14, 14, 12, 13, 16, 34])
    ws.row_dimensions[3].height = 44
    for i, r in enumerate(df.itertuples(index=False), start=1):
        row = 3 + i
        name, domain = pretty(r.taxon)
        body(ws, row, [i, name, domain, int(r.tfidf_rank), int(r.perm_rank),
                       f"=AVERAGE(D{row},E{row})", f"=ABS(D{row}-E{row})",
                       int(r.n_studies_present), float(r.prevalence),
                       float(r.mean_rel_abundance), var_lookup(row, "C"), r.taxon],
             [None, None, None, "0", "0", "0.0", "0", "0", "0.0%", "0.000%", "0.00E+00",
              None])
        ws.cell(row=row, column=12).font = Font(name=FONT, size=9, color="777777")
    ws.freeze_panes = "C4"
    return 3 + len(df)


def variance_sheet(wb, means, names):
    """One row per phylum, one column per study (mean relative abundance in that study).
    Variance, SD, mean and the number of studies where the phylum appears are formulas
    over the study columns, so the numbers recompute if a study column is removed."""
    ws = wb.create_sheet(VAR_SHEET)
    ws.cell(row=1, column=1, value="Mean relative abundance of each phylum in each project, "
            "and its variance across the 96 projects").font = Font(name=FONT, bold=True,
                                                                     size=12)
    fixed = ["SILVA name", "Phylum", "Variance across\nprojects", "SD across\nprojects",
             "Mean of the\nproject means", f"Projects where\npresent (of {N_STUDIES})"]
    studies = list(means.columns)
    labels = fixed + [names.loc[s, "project_name"] for s in studies]
    header(ws, 3, labels, [34, 28, 14, 12, 13, 14] + [11] * len(studies))
    ws.row_dimensions[3].height = 44
    for j, s in enumerate(studies, start=len(fixed) + 1):           # BioProject above
        c = ws.cell(row=2, column=j, value=s)
        c.font = Font(name=FONT, size=8, color="777777")
        c.alignment = Alignment(horizontal="center")
    first = get_column_letter(len(fixed) + 1)
    last = get_column_letter(len(fixed) + len(studies))
    order = means.var(axis=1).sort_values(ascending=False).index    # highest variance first
    for i, taxon in enumerate(order):
        row = VAR_FIRST + i
        span = f"{first}{row}:{last}{row}"
        values = [taxon, pretty(taxon)[0], f"=VAR({span})", f"=STDEV({span})",
                  f"=AVERAGE({span})", f'=COUNTIF({span},">0")']
        values += [float(v) for v in means.loc[taxon, studies]]
        fmts = [None, None, "0.00E+00", "0.000%", "0.000%", "0"] + ["0.000%"] * len(studies)
        body(ws, row, values, fmts)
    ws.freeze_panes = ws.cell(row=VAR_FIRST, column=len(fixed) + 1)
    ws.auto_filter.ref = f"A3:{last}{VAR_FIRST + len(order) - 1}"
    note(ws, VAR_FIRST + len(order) + 1,
         "Each study column is the mean relative abundance of the phylum over that project's "
         "modelled samples (6 body sites). Variance and SD are the sample variance and sample "
         "SD across the 96 projects (Excel VAR / STDEV). Rows are sorted by variance. Source: "
         "outputs/mean_abundance_by_study.csv (experiments/mean_abundance_by_study.py).", 12)
    return ws


def main():
    tf = pd.read_csv(ROOT / "outputs" / "tfidf_vs_permutation.csv")
    tf["combined"] = (tf.tfidf_rank + tf.perm_rank) / 2
    lq = pd.read_csv(ROOT / "outputs" / "low_quality_studies.csv")
    gut_ref = json.loads((ROOT / "outputs" / "low_quality_reference.json").read_text())[
        "gut_other_studies"]
    means = pd.read_csv(ROOT / "outputs" / "mean_abundance_by_study.csv", index_col=0)
    names = pd.read_csv(ROOT / "outputs" / "study_names.csv", index_col=0)
    assert len(means) == 134 and set(tf.taxon) == set(means.index), "taxa mismatch"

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
         "reach this list by construction; see the 'Disagreements' tab.", 10)

    # 2) the disagreements, with a plain-language reason
    ws = wb.create_sheet("Disagreements")
    ws.cell(row=1, column=1, value="Phyla where the two methods disagree most").font = \
        Font(name=FONT, bold=True, size=12)
    labels = ["Phylum", "TF-IDF rank", "Permutation\nrank", "Rank gap",
              f"Studies present\n(of {N_STUDIES})", "Mean relative\nabundance", "Pattern",
              "Why"]
    header(ws, 3, labels, [30, 11, 12, 10, 14, 13, 22, 70])
    why_model = ("Present in every study, so its IDF (and TF-IDF) is 0 by construction. The "
                 "study signal is in HOW MUCH of it there is, which the classifier sees and "
                 "TF-IDF cannot.")
    why_tfidf = ("Present in a minority of studies at near-zero abundance. TF-IDF rewards "
                 "rarity, but the reads are too few for the classifier to use.")
    row = 4
    for group, pattern, why in [(MODEL_ONLY, "Model only", why_model),
                                (TFIDF_ONLY, "TF-IDF only", why_tfidf)]:
        for t in group:
            r = tf.set_index("taxon").loc[t]
            body(ws, row, [pretty(t)[0], int(r.tfidf_rank), int(r.perm_rank),
                           f"=ABS(B{row}-C{row})", int(r.n_studies_present),
                           float(r.mean_rel_abundance), pattern, why],
                 [None, "0", "0", "0", "0", "0.000%", None, None])
            ws.cell(row=row, column=8).alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[row].height = 42
            row += 1

    # 3) all 134, sortable
    ws = wb.create_sheet("All 134 phyla")
    all_sorted = tf.sort_values(["perm_rank", "tfidf_rank"])
    last = ranking_sheet(ws, all_sorted, "All 134 phyla (sorted by permutation-importance "
                                         "rank; use the filter arrows to re-sort)")
    ws.auto_filter.ref = f"A3:L{last}"

    # 3b) variance of the mean relative abundance across projects (06/10 meeting)
    variance_sheet(wb, means, names)

    # 4) low-quality studies
    ws = wb.create_sheet("Low-quality studies")
    ws.cell(row=1, column=1, value="Studies with zero Firmicutes or >40% unassigned reads "
            "(samples used in modelling, 6 body sites)").font = Font(name=FONT, bold=True, size=12)
    labels = ["BioProject", "Study", "Samples", "Body sites (samples)", "Variable\nregion",
              "Instrument", "Country", "Median reads\nper sample", "Unassigned\nreads",
              "Firmicutes", "Bacteroidota", "Proteobacteria", "Zero\nFirmicutes?",
              ">40%\nunassigned?", "Largest components"]
    header(ws, 3, labels, [14, 15, 9, 22, 9, 20, 13, 12, 11, 11, 12, 13, 10, 11, 60])
    ws.cell(row=2, column=9, value=0.40).number_format = "0%"
    ws.cell(row=2, column=8, value="Cutoff:").font = Font(name=FONT, size=9, bold=True)
    ws.cell(row=2, column=9).font = Font(name=FONT, size=9, color="0000FF")
    ws.cell(row=2, column=9).comment = Comment(
        "Unassigned-read cutoff suggested by the professor in the 22/09 meeting. "
        "Edit to re-flag.", "Vinicius")
    for i, r in enumerate(lq.itertuples(index=False)):
        row = 4 + i
        body(ws, row, [r.project, r.name, int(r.n), r.body_sites.replace("|", ", "),
                       r.region, r.instrument, r.country, int(r.median_depth),
                       float(r.unassigned), float(r.firmicutes), float(r.bacteroidota),
                       float(r.proteobacteria),
                       f'=IF(J{row}=0,"Yes","No")', f'=IF(I{row}>$I$2,"Yes","No")',
                       r.top4.replace("Euk:", "Eukaryota: ")],
             [None, None, "0", None, None, None, None, "#,##0", "0.0%", "0.0%", "0.0%",
              "0.0%", None, None, None])
    ref = 4 + len(lq) + 1
    ws.cell(row=ref, column=2, value="Reference: gut samples in all other studies").font = \
        Font(name=FONT, size=10, italic=True)
    for col, v in [(9, gut_ref["unassigned"]), (10, gut_ref["firmicutes"]),
                   (11, gut_ref["bacteroidota"])]:
        c = ws.cell(row=ref, column=col, value=v)
        c.number_format = "0.0%"
        c.font = Font(name=FONT, size=10, italic=True, color="0000FF")
        c.alignment = Alignment(horizontal="center")
    note(ws, ref + 2, "Values are the mean relative abundance over each study's modelled "
         "samples. Blue = value computed by the quality check "
         "(outputs/low_quality_reference.json). MILKM-RU-2024 (breast milk) also has zero "
         "Firmicutes but is not modelled: milk is not one of the 6 eligible body sites, which "
         "is why the modelled data has 4 zero-Firmicutes studies, not 5.", 15)
    ws.freeze_panes = "C4"

    # 5) notes
    ws = wb.create_sheet("Notes")
    lines = [
        ("What the two rankings measure", True),
        ("TF-IDF rank: each study is treated as a document and each phylum as a word. A phylum "
         "scores high when it is abundant in a few studies and absent from most. No model is "
         "trained. Computed by experiments/tfidf_study_features.py.", False),
        ("Permutation-importance rank: how much the accuracy of the study classifier (a random "
         "forest that predicts which study a sample came from) drops when that phylum's values "
         "are shuffled. Computed by experiments/study_feature_importance.py.", False),
        ("Agreement between the two: Spearman rho = 0.60 over all 134 phyla (computed on the raw "
         "scores in outputs/tfidf_vs_permutation.csv).", False),
        ("Ties: 91 phyla have zero permutation importance and share rank 86; 14 phyla are never "
         "detected in the modelled samples and tie in both rankings.", False),
        ("Variance of mean relative abundance across projects", True),
        ("For each phylum, its mean relative abundance is computed within each of the 96 "
         "projects; the variance is then taken across those 96 project means (sample variance). "
         "The 'Variance by project' tab holds the full phylum x project table, and the ranking "
         "tabs look the variance up from it. A related table in the round-4 protocol analysis "
         "(outputs/phylum_spread_vs_importance.csv) uses only the 87 projects with >= 40 "
         "samples, so its SDs differ slightly.", False),
        ("Source files", True),
        ("outputs/tfidf_vs_permutation.csv (134 phyla, 96 studies); "
         "outputs/low_quality_studies.csv; outputs/mean_abundance_by_study.csv.", False),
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
