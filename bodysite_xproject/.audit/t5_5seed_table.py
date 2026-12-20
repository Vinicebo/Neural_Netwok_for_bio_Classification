"""README tables of the T5 five-seed run (A, P1, D, DEBIAS-M by instrument), from the saved CSVs.

Run from bodysite_xproject/:  PYTHONIOENCODING=utf-8 python .audit/t5_5seed_table.py
Every cell is mean ± sd (ddof=1) over seeds 0-4 on the same frozen folds. Differences are paired by
seed. Before printing, the script (1) checks that raw and debiasm_project match the saved A and D of
`outputs/debiasm/compendium/debiasm_runs.csv`, and (2) recomputes the five region metrics of the
T5 arms from the saved per-sample predictions and compares them with the run's CSV.
"""
import numpy as np
import pandas as pd

T5 = "outputs/instrument_correction"
SEEDS = [0, 1, 2, 3, 4]
NAMES = ["accuracy", "balacc", "f1_weighted", "macro_f1", "micro_f1"]
LABEL = {"raw": "A, raw genus", "P1": "P1, PCA(32) per fold", "debiasm_project": "D, DEBIAS-M by project",
         "debiasm_instrument": "DEBIAS-M by instrument"}
ORDER = ["raw", "P1", "debiasm_project", "debiasm_instrument"]

runs = pd.read_csv(f"{T5}/results_per_seed.csv")
P1 = pd.read_csv("outputs/compendium_linear/runs.csv")
P1 = P1[P1.arm == "P1"].set_index("seed")
saved = pd.read_csv("outputs/debiasm/compendium/debiasm_runs.csv").set_index("condition")
by = {m: runs[runs.method == m].set_index("seed") for m in ORDER if m != "P1"}
by["P1"] = P1
for m, d in by.items():
    assert sorted(d.index) == SEEDS, (m, sorted(d.index))

# (1) gates against the saved A and D, per seed
for s in SEEDS:
    a, d = saved.loc[f"A/s{s}"], saved.loc[f"D/s{s}"]
    for key, col_run, col_saved, ref in [("raw", "lopo_balacc", "lopo_balacc", a),
                                         ("raw", "study_control_acc", "study_control_acc", a),
                                         ("debiasm_project", "lopo_balacc", "lopo_foldmodel_balacc", d),
                                         ("debiasm_project", "study_control_acc", "study_control_acc", d)]:
        assert abs(by[key].loc[s, col_run] - ref[col_saved]) < 0.001, (key, s, col_run)


# (2) the region metrics recomputed from the saved predictions
def metrics(t, y, k):
    cm = np.zeros((k, k))
    np.add.at(cm, (t, y), 1)
    tp, true, pred, n = np.diag(cm), cm.sum(1), cm.sum(0), cm.sum()
    f1 = 2 * tp / np.maximum(true + pred, 1)
    present, seen = true > 0, (true + pred) > 0
    acc = tp.sum() / n
    return [acc, (tp / np.maximum(true, 1) * present).sum() / present.sum(), (f1 * true).sum() / n,
            (f1 * seen).sum() / seen.sum(), acc]


for key in ["raw", "debiasm_project", "debiasm_instrument"]:
    for s in SEEDS:
        d = pd.read_csv(f"{T5}/predictions/{key}_s{s}.csv.gz")
        d = d[d.scored]
        classes = sorted(d.region.unique())
        got = metrics(pd.Categorical(d.region, classes).codes, pd.Categorical(d.pred, classes).codes,
                      len(classes))
        assert len(d) == 37378, (key, s, len(d))
        for i, m in enumerate(NAMES):   # the saved CSVs are rounded to 4 digits
            assert abs(got[i] - by[key].loc[s, f"lopo_{m}"]) < 6e-5, (key, s, m)


def ms(v, nd=3):
    v = np.asarray(v, float)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}"


def table(prefix, keys=ORDER):
    print("| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |")
    print("|---|---|---|---|---|---|")
    for k in keys:
        print(f"| {LABEL[k]} | " + " | ".join(ms(by[k][f"{prefix}_{m}"]) for m in NAMES) + " |")


print(f"Region LOPO, 263 projects, 37,378 scored samples; n = {len(SEEDS)} seeds\n")
table("lopo")
print("\nMixed 5-fold\n")
table("mixed")
print("\nControls (lower is better)\n")
print("| Arm | Study control | Study, balanced | Instrument control | Instrument, balanced |")
print("|---|---|---|---|---|")
for k in ORDER:
    d = by[k]
    inst = ["n/a", "n/a"] if k == "P1" else [ms(d.instrument_fp_acc), ms(d.instrument_fp_bacc)]
    print(f"| {LABEL[k]} | {ms(d.study_control_acc)} | {ms(d.study_control_balacc)} | {inst[0]} | {inst[1]} |")
print("\nDEBIAS-M's own classifier\n")
print("| Arm (DEBIAS-M's own classifier) | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |")
print("|---|---|---|---|---|---|")
for k in ["debiasm_project", "debiasm_instrument"]:
    print(f"| {LABEL[k]} | " + " | ".join(ms(by[k][f"head_{m}"]) for m in NAMES) + " |")

print("\nPer seed\n")
print("| Seed | A region | D region | DEBIAS-M inst. region | A instrument | D instrument | "
      "DEBIAS-M inst. instrument | meets criterion vs A |")
print("|---|---|---|---|---|---|---|---|")
ok = []
for s in SEEDS:
    a, d, x = by["raw"].loc[s], by["debiasm_project"].loc[s], by["debiasm_instrument"].loc[s]
    meets = (x.instrument_fp_bacc - a.instrument_fp_bacc <= -0.02) and (x.lopo_balacc - a.lopo_balacc >= -0.01)
    ok.append(meets)
    print(f"| {s} | {a.lopo_balacc:.4f} | {d.lopo_balacc:.4f} | {x.lopo_balacc:.4f} | {a.instrument_fp_bacc:.4f} | "
          f"{d.instrument_fp_bacc:.4f} | {x.instrument_fp_bacc:.4f} | {'yes' if meets else 'no'} |")

print("\nPaired differences by seed (mean ± sd, and the seeds where the metric is lower)\n")
print("| Arm | Δ region balanced | Δ study control | Δ instrument, balanced | meets the T5 criterion |")
print("|---|---|---|---|---|")


def diff(col, x, ref):
    v = np.array([by[x].loc[s, col] - by[ref].loc[s, col] for s in SEEDS])
    return f"{v.mean():+.3f} ± {v.std(ddof=1):.3f} (lower in {int((v < 0).sum())}/{len(v)})"


for x in ["debiasm_project", "debiasm_instrument"]:
    n_ok = sum((by[x].loc[s, "instrument_fp_bacc"] - by["raw"].loc[s, "instrument_fp_bacc"] <= -0.02)
               and (by[x].loc[s, "lopo_balacc"] - by["raw"].loc[s, "lopo_balacc"] >= -0.01) for s in SEEDS)
    print(f"| {LABEL[x]} vs A | {diff('lopo_balacc', x, 'raw')} | {diff('study_control_acc', x, 'raw')} | "
          f"{diff('instrument_fp_bacc', x, 'raw')} | {n_ok}/5 seeds |")
print(f"| {LABEL['debiasm_instrument']} vs D | {diff('lopo_balacc', 'debiasm_instrument', 'debiasm_project')} | "
      f"{diff('study_control_acc', 'debiasm_instrument', 'debiasm_project')} | "
      f"{diff('instrument_fp_bacc', 'debiasm_instrument', 'debiasm_project')} | not a criterion arm |")
print(f"| {LABEL['debiasm_instrument']} vs P1 | {diff('lopo_balacc', 'debiasm_instrument', 'P1')} | "
      f"{diff('study_control_acc', 'debiasm_instrument', 'P1')} | n/a | not a criterion arm |")
dr = np.array([by["debiasm_instrument"].loc[s, "lopo_balacc"] - by["raw"].loc[s, "lopo_balacc"] for s in SEEDS])
di = np.array([by["debiasm_instrument"].loc[s, "instrument_fp_bacc"] - by["raw"].loc[s, "instrument_fp_bacc"]
               for s in SEEDS])
ds = np.array([by["debiasm_instrument"].loc[s, "study_control_acc"] - by["raw"].loc[s, "study_control_acc"]
               for s in SEEDS])
print(f"\nDEBIAS-M by instrument vs A, over the 5 seeds: region {dr.min():+.3f} to {dr.max():+.3f}; "
      f"instrument, balanced {di.min():+.3f} to {di.max():+.3f}; study control {ds.min():+.3f} to {ds.max():+.3f}")
print("\nSeconds per seed, DEBIAS-M by instrument:", ", ".join(f"{v:,.0f}" for v in by["debiasm_instrument"].seconds),
      f"(total {by['debiasm_instrument'].seconds.sum() / 3600:.1f} h)")
print("Seconds per seed, raw:", ", ".join(f"{v:,.0f}" for v in by["raw"].seconds))
print("Seconds per seed, D:", ", ".join(f"{v:,.0f}" for v in by["debiasm_project"].seconds))
print(f"\nCriterion met by DEBIAS-M by instrument in {sum(ok)}/5 seeds. ALL CROSS-CHECKS PASSED")
