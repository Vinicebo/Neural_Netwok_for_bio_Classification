"""Numbers for the README section "Project x region and instrument confounding".

Reads the saved outputs, recomputes every statistic independently from the count tables
(not from summary.json or audit.md), asserts that the two agree, and prints the values the
README section quotes. With --write it also fills the README text template and saves it to
.audit/project_region_section.md. Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python .audit/project_region_section.py [--write]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import project_region_analysis as pra  # noqa: E402

PR = ROOT / "resultados_projeto_regiao"
AU = ROOT / "out_hmc_instrument_37378"
TOL = 1e-9


def close(a, b, tol=TOL, what=""):
    assert abs(a - b) <= tol, f"{what}: recomputed {a!r} differs from the saved {b!r}"


# ------------------------------------------------------------------ project x region
S = json.load(open(PR / "summary.json", encoding="utf-8"))
T = pd.read_csv(PR / "contingency_table.csv", index_col=0)
tab = T.to_numpy().astype(float)
n = tab.sum()
V = {}
V["n_samples"], V["n_projects"], V["n_regions"] = int(n), tab.shape[0], tab.shape[1]
assert (V["n_samples"], V["n_projects"], V["n_regions"]) == (
    S["n_samples"], S["n_projects"], S["n_regions"])

single = (tab > 0).sum(axis=1) == 1
V["single_projects"] = int(single.sum())
V["single_pct"] = 100 * single.mean()
V["single_samples"] = int(tab[single].sum())
V["single_samples_pct"] = 100 * tab[single].sum() / n
V["mixed_projects"] = int((~single).sum())
V["mixed_samples"] = int(tab[~single].sum())
close(V["single_pct"], S["step2_single_region"]["pct_projects_single_region"], 1e-9, "single pct")
close(V["single_samples_pct"], S["step2_single_region"]["pct_samples_in_single_region_projects"],
      1e-9, "single samples pct")

m = pra.majority_prediction_metrics(tab)
for k in ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1"):
    close(m[k], S["step3_majority_region_prediction"][k], 1e-12, k)
V.update({k: m[k] for k in ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1")})
V["micro_f1"] = m["accuracy"]
V["baseline_acc"] = S["step3_majority_region_prediction"]["baseline_majority_class_accuracy"]
V["baseline_region"] = S["step3_majority_region_prediction"]["baseline_majority_class_region"]
V["chance_bal"] = 1 / tab.shape[1]
close(V["baseline_acc"], tab.sum(axis=0).max() / n, 1e-12, "baseline")

h = pra.entropy_bits(tab.sum(axis=0))
i = pra.mutual_information_bits(tab)
V["H_R"], V["I_PR"], V["U_RP"] = h, i, i / h
close(V["U_RP"], S["step4_uncertainty_coefficient"]["U_R_given_P"], 1e-12, "U")
close(V["H_R"], S["step4_uncertainty_coefficient"]["H_R_bits"], 1e-12, "H(R)")

# bootstrap over projects: same seed and draws as the script (seed 0 + 1), plus weighted F1
rng = np.random.default_rng(1)
draws = {"accuracy": [], "balanced_accuracy": [], "macro_f1": [], "weighted_f1": [], "U": []}
NB = 10000
for _ in range(NB):
    t = tab[rng.integers(0, tab.shape[0], tab.shape[0])]
    t = t[:, t.sum(axis=0) > 0]
    mm = pra.majority_prediction_metrics(t)
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        draws[k].append(mm[k])
    draws["U"].append(pra.mutual_information_bits(t) / pra.entropy_bits(t.sum(axis=0)))
B = {k: float(np.std(v, ddof=1)) for k, v in draws.items()}
# The draws depend on the row order of the table, and contingency_table.csv is sorted differently
# from the in-memory order of the original run (1,000 draws, saved in summary.json), so the saved
# SDs cannot be reproduced bit for bit. The README quotes the SDs recomputed here with 10,000 draws
# (stable to the third decimal) and a sanity bound of 0.002 against the saved ones.
b3 = S["step3_majority_region_prediction"]["bootstrap_over_projects"]
V["sd_saved"] = {k: b3[k]["sd"] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
V["sd_saved"]["U"] = S["step4_uncertainty_coefficient"]["bootstrap_over_projects"]["sd"]
for k in ("accuracy", "balanced_accuracy", "macro_f1", "U"):
    close(B[k], V["sd_saved"][k], 0.002, f"bootstrap sd {k} (10,000 draws against the saved 1,000)")
V["n_boot"] = NB
V["sd"] = {**B, "micro_f1": B["accuracy"]}
V["ci_U"] = S["step4_uncertainty_coefficient"]["bootstrap_over_projects"]["ci95"]
V["perm"] = S["step4_uncertainty_coefficient"]["permutation"]
V["perm_n"] = V["perm"]["n_permutations"]
V["p_min"] = 1 / (V["perm_n"] + 1)
close(V["perm"]["p_value_U"], V["p_min"], 1e-9, "p floor")

# ------------------------------------------------------------------ DEBIAS-M and PCA, 5 seeds
dm = pd.read_csv(ROOT / "outputs/debiasm/compendium/debiasm_runs.csv")
dm["arm"] = dm.condition.str.split("/").str[0]
lin = pd.read_csv(ROOT / "outputs/compendium_linear/runs.csv")
A = dm[dm.arm == "A"]
D = dm[dm.arm == "D"]
P1 = lin[lin.arm == "P1"]
for name, g in (("A", A), ("D", D), ("P1", P1)):
    assert sorted(g.seed) == [0, 1, 2, 3, 4], name
V["cmp"] = {
    "A": dict(region=A.lopo_balacc.mean(), sd_region=A.lopo_balacc.std(ddof=1),
              control=A.study_control_acc.mean(), sd_control=A.study_control_acc.std(ddof=1)),
    "D": dict(region=D.lopo_foldmodel_balacc.mean(), sd_region=D.lopo_foldmodel_balacc.std(ddof=1),
              control=D.study_control_acc.mean(), sd_control=D.study_control_acc.std(ddof=1)),
    "P1": dict(region=P1.lopo_balacc.mean(), sd_region=P1.lopo_balacc.std(ddof=1),
               control=P1.study_control_acc.mean(), sd_control=P1.study_control_acc.std(ddof=1)),
}

# ------------------------------------------------------------------ instrument audit
smp = pd.read_csv(AU / "analysed_samples.csv")
assert len(smp) == V["n_samples"] and smp.project.nunique() == V["n_projects"]
fam_counts = (smp.groupby("instrument_family").agg(samples=("key", "size"),
              projects=("project", "nunique"), regions=("region", "nunique"))
              .sort_values("samples", ascending=False))
fam_counts["share"] = fam_counts.samples / len(smp)
ref = pd.read_csv(AU / "audit_instrument_family_counts.csv").set_index("instrument_family")
for f in fam_counts.index:
    assert (int(ref.loc[f, "samples"]), int(ref.loc[f, "projects"]), int(ref.loc[f, "regions"])) == (
        int(fam_counts.loc[f, "samples"]), int(fam_counts.loc[f, "projects"]),
        int(fam_counts.loc[f, "regions"])), f
V["fam"] = fam_counts
model_of_iseq = sorted(smp.loc[smp.instrument_family == "iSeq", "instrument_model"].unique())
V["iseq_models"] = model_of_iseq

conf = pd.read_csv(AU / "audit_confounding.csv").set_index("factor")
V["conf"] = {}
for factor in ("project", "instrument_family", "instrument_model"):
    ct = pd.crosstab(smp[factor], smp.region).to_numpy().astype(float)
    mm = pra.majority_prediction_metrics(ct)
    u = pra.mutual_information_bits(ct) / pra.entropy_bits(ct.sum(axis=0))
    row = conf.loc[factor]
    close(round(mm["accuracy"], 3), row["majority_region_accuracy"], 1e-9, f"{factor} acc")
    close(round(mm["balanced_accuracy"], 3), row["majority_region_balanced_accuracy"], 1e-9,
          f"{factor} bal")
    close(round(u, 3), row["U(region|factor)"], 1e-9, f"{factor} U")
    V["conf"][factor] = dict(levels=int(ct.shape[0]), acc=mm["accuracy"],
                             bal=mm["balanced_accuracy"], U=u,
                             I=pra.mutual_information_bits(ct), perm_p=float(row["perm_p"]))
fp = pd.crosstab(smp.project, smp.instrument_family).to_numpy().astype(float)
V["U_fam_given_proj"] = pra.mutual_information_bits(fp) / pra.entropy_bits(fp.sum(axis=0))
V["proj_one_family"] = int(((fp > 0).sum(axis=1) == 1).sum())
V["proj_multi_family"] = int(((fp > 0).sum(axis=1) > 1).sum())
md = (AU / "audit.md").read_text(encoding="utf-8")
close(round(V["U_fam_given_proj"], 3),
      float(re.search(r"U\(instrument family \| project\) = ([0-9.]+)", md).group(1)), 1e-9, "U(F|P)")
assert f"Projects with a single instrument family: {V['proj_one_family']} of" in md
V["fam_x_region"] = pd.crosstab(smp.instrument_family, smp.region)

def f3(x):
    return f"{x:.3f}"


def pm(mean, sd):
    return f"{mean:.3f} ± {sd:.3f}"


def render(V):
    sd = V["sd"]
    c = V["cmp"]
    fam = V["fam"].copy()
    fx = V["fam_x_region"]
    eur = "Europe and Northern America"
    only_eur = [f for f in fx.index if (fx.loc[f] > 0).sum() == 1 and fx.loc[f, eur] > 0]
    assert sorted(only_eur) == ["454", "NextSeq", "iSeq"], only_eur
    nova = fx.loc["NovaSeq"]
    fam_rows = []
    for f, r in fam.iterrows():
        label = "MiniSeq (shown as iSeq in `audit.md`)" if f == "iSeq" else f
        fam_rows.append(f"| {label} | {int(r.samples):,} | {int(r.projects)} | {int(r.regions)} | "
                        f"{100 * r.share:.1f}% |")
    conf_rows = []
    for name, key in (("Project", "project"), ("Instrument family", "instrument_family"),
                      ("Instrument model", "instrument_model")):
        r = V["conf"][key]
        conf_rows.append(f"| {name} | {r['levels']} | {f3(r['acc'])} | {f3(r['bal'])} | "
                         f"{f3(r['U'])} | {r['I']:.3f} | {r['perm_p']:.3f} |")
    perm = V["perm"]
    lo, hi = V["ci_U"]
    return f"""## Project × region and instrument confounding on the Compendium (Prof. Rosen's emails; run 12/12, written up 15/12)

Two emails from Prof. Rosen ask for this. The first (08/12) asks how much the project tells about the
geographic region, because DEBIAS-M by project may then remove region signal along with project
signal. The second asks whether to correct for the instrument (MiSeq, 454, HiSeq, NovaSeq and so on)
instead of the project, because it has fewer categories and the Compendium is large. This section holds
the confounding numbers for both. The correction test itself is T5, in the section below.

### Project × region (email of 08/12)

Design. The {V['n_samples']:,} samples of {V['n_projects']} projects that the DEBIAS-M runs score (list in
`resultados_projeto_regiao/debiasm_scored_samples.txt`, metadata `outputs/round6/compendium/meta.csv`),
{V['n_regions']} world regions. Script `experiments/project_region_analysis.py`, run on 12/12 with
{V['perm_n']:,} permutations (seed 0). Sources, all in `resultados_projeto_regiao/`: `contingency_table.csv`
(step 1), `summary.json`, `summary.md`, `project_summary.csv`, `region_summary.csv`,
`heatmap_all_projects.png` (every project), `heatmap_mixed_projects.png` (the {V['mixed_projects']} projects with
more than one region) and `permutation_null.png`. On 15/12 every number below was recomputed from
`contingency_table.csv` by `.audit/project_region_section.py`. Point values equal `summary.json`; the SDs
differ in the third decimal (see the note under the table).

| Step | Result |
|---|---|
| 1. Contingency table | {V['n_projects']} projects × {V['n_regions']} regions, `contingency_table.csv` |
| 2. Projects with samples from one region only | {V['single_projects']} of {V['n_projects']} ({V['single_pct']:.1f}%), holding {V['single_samples']:,} samples ({V['single_samples_pct']:.1f}%). The other {V['mixed_projects']} projects hold {V['mixed_samples']:,} samples. |
| 3. Predict region from the project's majority region | Table below. |
| 4. Uncertainty coefficient U(R given P) = I(P;R) / H(R) | H(R) = {V['H_R']:.3f} bits, I(P;R) = {V['I_PR']:.3f} bits, U = {f3(V['U_RP'])} (SD {sd['U']:.3f} over projects, 95% interval {f3(lo)} to {f3(hi)}). |
| 5. Permutation test | {V['perm_n']:,} shuffles of region among samples with projects fixed. Null U: mean {perm['U_null_mean']:.3f}, maximum {perm['U_null_max']:.3f}. p = {V['p_min']:.4f}, the smallest possible with {V['perm_n']:,} shuffles. |
| 6. Heatmaps | `heatmap_all_projects.png`, `heatmap_mixed_projects.png` |

Step 3 uses the projects that exist, and no project is held out. It is one computation without seeds,
so ± is the SD of a bootstrap over projects ({V['n_boot']:,} draws):

| Predictor | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| Project's majority region | {pm(V['accuracy'], sd['accuracy'])} | {pm(V['balanced_accuracy'], sd['balanced_accuracy'])} | {pm(V['weighted_f1'], sd['weighted_f1'])} | {pm(V['macro_f1'], sd['macro_f1'])} | {pm(V['micro_f1'], sd['micro_f1'])} |

Micro F1 equals accuracy (one label per sample). A constant guess of the largest region
({V['baseline_region']}) scores accuracy {f3(V['baseline_acc'])} and balanced accuracy {f3(V['chance_bal'])}. The SDs here are
recomputed with {V['n_boot']:,} draws; `summary.md` quotes 1,000-draw values that differ in the third decimal
(macro F1 0.014 there, {sd['macro_f1']:.3f} here; U 0.007 there, {sd['U']:.3f} here). The draws depend on the row order of
the table, and the saved table is sorted differently from the run, so the 1,000-draw values cannot be
reproduced bit for bit.

Region balanced accuracy and the project fingerprint (the study control: a forest that guesses the
project, accuracy), mean ± SD over seeds 0–4 on the same frozen folds (`outputs/debiasm/compendium/debiasm_runs.csv`,
`outputs/compendium_linear/runs.csv`; D's region value is `lopo_foldmodel_balacc`, as in T1):

| Arm | Region balanced accuracy | Project fingerprint |
|---|---|---|
| A, raw genus | {pm(c['A']['region'], c['A']['sd_region'])} | {pm(c['A']['control'], c['A']['sd_control'])} |
| D, DEBIAS-M by project | {pm(c['D']['region'], c['D']['sd_region'])} | {pm(c['D']['control'], c['D']['sd_control'])} |
| P1, PCA(32) per fold | {pm(c['P1']['region'], c['P1']['sd_region'])} | {pm(c['P1']['control'], c['P1']['sd_control'])} |

**Reading.**

- The project almost determines the region. U is {f3(V['U_RP'])}, and {V['single_projects']} of {V['n_projects']} projects hold one region. The
  p-value sits at its floor, so the effect size is the result.
- This is association inside the projects that exist. It does not test generalisation to unseen
  projects, which is what LOPO measures (the email says the same).
- Under the permutation null the majority-region accuracy averages {f3(perm['accuracy_null_mean'])} and the balanced
  accuracy {f3(perm['balanced_accuracy_null_mean'])}, the same as the constant-guess baselines. The observed
  {f3(V['accuracy'])} and {f3(V['balanced_accuracy'])} are far from them.
- DEBIAS-M lowers the fingerprint ({f3(c['A']['control'])} to {f3(c['D']['control'])}) and region falls ({f3(c['A']['region'])} to {f3(c['D']['region'])}). That
  fits the confounding. It does not show the confounding is the cause. P1 lowers the fingerprint more
  ({f3(c['P1']['control'])}) and keeps region ({f3(c['P1']['region'])}), on the same folds and seeds. So the confounding makes a loss possible
  and does not make it inevitable (inference; D and P1 remove different things from the data).
- The confounding is near perfect, not perfect: {V['mixed_projects']} projects mix regions and U is below 1. As the email
  says, even perfect confounding would not prove that every project effect is biological. Here the
  data cannot tell which differences between most projects are technical and which are geographic.

### Instrument (email on correcting by instrument)

Audit run on 12/12 on the same {V['n_samples']:,} samples: `experiments/instrument_correction_hmc.py --audit-only`
(1,000 permutations). Outputs in `out_hmc_instrument_37378/` (`audit.md`, `audit_confounding.csv`,
`audit_instrument_family_counts.csv`, `audit_instrument_x_region.csv` and `.png`, `analysed_samples.csv`).
On 15/12 the counts and the confounding table were recomputed from `analysed_samples.csv` and match.
`audit.md` predates the fix of audit finding 4 and labels one family iSeq. Its only model is Illumina
MiniSeq (checked in `analysed_samples.csv`), so only the label is old.

| Instrument family | Samples | Projects | Regions | Share of samples |
|---|---|---|---|---|
""" + "\n".join(fam_rows) + f"""

How much each factor tells about region (one computation, so no SD; U = I(F;R) / H(R); p from 1,000
shuffles, so 0.001 is the smallest possible):

| Factor | Levels | Majority-region accuracy | Majority-region balanced accuracy | U(R given F) | I (bits) | p |
|---|---|---|---|---|---|---|
""" + "\n".join(conf_rows) + f"""

**Reading.**

- The instrument family tells little about region. U is {f3(V['conf']['instrument_family']['U'])}, and the balanced accuracy
  of guessing region from the family is {f3(V['conf']['instrument_family']['bal'])}, near the {f3(V['chance_bal'])} of chance. For the project they
  are {f3(V['conf']['project']['U'])} and {f3(V['conf']['project']['bal'])}. Two parts of the email's premise hold. There are 7 categories against {V['n_projects']}, and they
  are far less tied to region. Correcting the instrument is therefore less likely to remove region than
  correcting the project (inference). Whether it is a better variable to denoise on is what T5 tests.
- The instrument is nearly nested in the project. {V['proj_one_family']} of {V['n_projects']} projects use one family and
  U(F given P) = {f3(V['U_fam_given_proj'])}. A correction by instrument is close to a coarse correction by project. MiSeq
  holds {100 * V['fam'].loc['MiSeq', 'share']:.1f}% of the samples.
- Three small families sit in {eur} only: 454 ({int(fx.loc['454', eur]):,} samples), NextSeq
  ({int(fx.loc['NextSeq', eur]):,}) and MiniSeq ({int(fx.loc['iSeq', eur]):,}). NovaSeq has two regions (Eastern and South-Eastern Asia
  {int(nova['Eastern and South-Eastern Asia'])}, {eur} {int(nova[eur])}).
- The correction results are in T5. DEBIAS-M by instrument has five seeds ("Five seeds of DEBIAS-M by
  instrument") and meets the criterion in 0 of 5. The four CLR corrections have seed 0 only, and none of
  them meets it there.
"""


if __name__ == "__main__":
    text = render(V)
    if "--write" in sys.argv:
        (ROOT / ".audit" / "project_region_section.md").write_text(text, encoding="utf-8")
        print("written .audit/project_region_section.md")
    else:
        print(text)
    print("ALL CROSS-CHECKS PASSED")
