"""Excel table of the dots in figure 4 (fig_variance_by_taxon.png), requested at the 27/10 meeting.

One row per dot:
    sheet "Phyla (left panel)"   the 25 phyla with mean of project means >= 0.01%
    sheet "Genera (right panel)" the 50 most abundant genera
Same numbers as outputs/variance_by_taxon.csv (experiments/variance_by_taxon.py), which draws
the figure. x = mean of the project means, y = SD of the project means, colour = eta^2 of body
site. CV and the position relative to the SD = mean line are Excel formulas.

Writes outputs/round6/fig4_dots.xlsx

Run from bodysite_xproject/:
    python experiments/export_fig4_dots.py
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs" / "variance_by_taxon.csv"
OUT = ROOT / "outputs" / "round6" / "fig4_dots.xlsx"
MIN_MEAN_PLOT = 1e-4  # same as variance_by_taxon.py
LABELLED = {"Firmicutes", "Proteobacteria", "Unassigned (no domain)", "Bacteroidota",
            "Actinobacteriota", "Fusobacteriota", "Patescibacteria", "Lysobacter",
            "Mitochondria", "Lactobacillus", "Staphylococcus", "Bacteroides", "Streptococcus"}
SITES = ["Gut", "Oral", "Skin", "Urogenital", "Nasal", "LowerAirway"]

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
LABEL_FILL = PatternFill("solid", fgColor="DDEBF7")
THIN = Side(style="thin", color="BFBFBF")

COLS = [  # header, source column or None for formula, number format, width
    ("Taxon", "name", None, 24),
    ("Labelled in figure", None, None, 10),
    ("Mean of project means (x axis)", "mean_of_project_means", "0.000%", 14),
    ("SD of project means (y axis)", "sd", "0.000%", 14),
    ("CV = SD / mean", None, "0.00", 10),
    ("Position vs SD = mean line", None, None, 13),
    ("η² body site (dot colour)", "eta2_body_site", "0.00", 11),
    ("η² body site, without low-quality studies", "eta2_body_site_no_lowq", "0.00", 13),
    ("Projects where present (of 96)", "n_projects_present", "0", 11),
    ("Min project mean", "min", "0.000%", 11),
    ("Max project mean", "max", "0.000%", 11),
] + [(f"Median, {s}", f"median_{s}", "0.000%", 11) for s in SITES] + [
    ("Full taxonomy (SILVA 138)", "taxon", None, 60),
]


def sheet(wb, title, d, note):
    ws = wb.create_sheet(title)
    ws["A1"] = note
    ws["A1"].font = Font(name=FONT, italic=True, size=10)
    hr = 3
    for j, (h, _, _, w) in enumerate(COLS, 1):
        c = ws.cell(hr, j, h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[hr].height = 58
    for i, (_, r) in enumerate(d.iterrows()):
        row = hr + 1 + i
        for j, (h, src, fmt, _) in enumerate(COLS, 1):
            if h == "Labelled in figure":
                v = "yes" if r["name"] in LABELLED else ""
            elif h == "CV = SD / mean":
                v = f"=IF(C{row}=0,\"\",D{row}/C{row})"
            elif h == "Position vs SD = mean line":
                v = f"=IF(D{row}>C{row},\"above\",\"below\")"
            else:
                v = r[src]
                if pd.isna(v):
                    v = None
                elif isinstance(v, float) and src == "n_projects_present":
                    v = int(v)
            c = ws.cell(row, j, v)
            c.font = Font(name=FONT, size=10, bold=(h == "Taxon" and r["name"] in LABELLED))
            c.border = Border(bottom=THIN)
            if fmt:
                c.number_format = fmt
            if r["name"] in LABELLED and j <= 2:
                c.fill = LABEL_FILL
    ws.freeze_panes = ws.cell(hr + 1, 2)
    ws.auto_filter.ref = f"A{hr}:{get_column_letter(len(COLS))}{hr + len(d)}"
    return ws


def main():
    v = pd.read_csv(SRC)
    phy = v[(v.level == "phylum") & (v.mean_of_project_means >= MIN_MEAN_PLOT)]
    gen = v[v.level == "genus"]
    phy = phy.sort_values("mean_of_project_means", ascending=False)
    gen = gen.sort_values("mean_of_project_means", ascending=False)
    assert len(phy) == 25 and len(gen) == 50, (len(phy), len(gen))

    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "Phyla (left panel)", phy,
          f"Left panel of figure 4: the {len(phy)} phyla (of 134) with mean of project means "
          "≥ 0.01%. One row per dot, sorted by mean.")
    sheet(wb, "Genera (right panel)", gen,
          "Right panel of figure 4: the 50 most abundant genera. One row per dot, sorted by mean.")

    ws = wb.create_sheet("Notes")
    notes = [
        ("What this is", "One row per dot of figure 4 (Variation of mean relative abundance across "
         "projects), as asked at the 27/10 meeting."),
        ("Data", "PRIME, 96 studies, 47,382 samples, 6 body sites, SILVA 138. No unassigned filter."),
        ("Project mean", "For each project, the relative abundance of the taxon in each sample "
         "(reads of the taxon / reads of the sample), averaged over the project's samples."),
        ("Mean of project means (x)", "The average of the 96 project means. Every project counts "
         "the same, whatever its size."),
        ("SD of project means (y)", "Standard deviation of the 96 project means: how much the "
         "taxon varies between projects."),
        ("CV", "SD / mean (formula). Variation relative to abundance; higher means more uneven "
         "between projects."),
        ("Position vs SD = mean line", "'above' when the SD is larger than the mean (the dashed "
         "line in the figure): the taxon is very abundant in a few projects and rare in most."),
        ("η² body site (colour)", "Share of the variation among (project, body site) means that "
         "body site explains, pairs with ≥ 5 samples. 1 = all variation is body site; 0 = all is "
         "variation between projects within the same body site."),
        ("η² without low-quality", "The same, leaving out the 6 low-quality studies (> 40% of "
         "reads not assigned to a phylum, or no Firmicutes)."),
        ("Median, <site>", "Median of the project means within that body site."),
        ("Labelled in figure", "The taxa named in the figure; highlighted in blue."),
        ("Source", "outputs/variance_by_taxon.csv, from experiments/variance_by_taxon.py; this "
         "workbook from experiments/export_fig4_dots.py."),
    ]
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 100
    for i, (k, t) in enumerate(notes, 1):
        ws.cell(i, 1, k).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(i, 2, t)
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT, len(phy), len(gen))


if __name__ == "__main__":
    main()
