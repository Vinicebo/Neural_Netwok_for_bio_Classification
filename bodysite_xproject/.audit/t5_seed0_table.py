"""README tables of the T5 seed-0 run, from the saved CSVs.

Run from bodysite_xproject/:  python .audit/t5_seed0_table.py
Region LOPO values get the sd of 2,000 bootstrap draws of the 263 scored projects (one seed, so
there is no sd over seeds); differences are paired on the same draws. Every point value computed
here from the saved predictions is checked against the run's CSV.
"""
import numpy as np
import pandas as pd

T5 = "outputs/instrument_correction"
runs = pd.read_csv(f"{T5}/results_per_seed.csv")
runs = runs[runs.seed == 0].set_index("method")
p1 = pd.read_csv("outputs/compendium_linear/runs.csv").set_index(["arm", "seed"]).loc[("P1", 0)]
ARMS = [("A, raw genus", "raw", f"{T5}/predictions/raw_s0.csv.gz"),
        ("P1, PCA(32) per fold", "P1", "outputs/compendium_linear/predictions/P1_s0.csv.gz"),
        ("D, DEBIAS-M by project", "debiasm_project", f"{T5}/predictions/debiasm_project_s0.csv.gz"),
        ("DEBIAS-M by instrument", "debiasm_instrument",
         f"{T5}/predictions/debiasm_instrument_s0.csv.gz"),
        ("CLR, uncorrected", "raw_clr", f"{T5}/predictions/raw_clr_s0.csv.gz"),
        ("center by instrument", "center_instrument", f"{T5}/predictions/center_instrument_s0.csv.gz"),
        ("combat by instrument", "combat_instrument", f"{T5}/predictions/combat_instrument_s0.csv.gz"),
        ("center, zeros kept", "center_nonzero_instrument",
         f"{T5}/predictions/center_nonzero_instrument_s0.csv.gz"),
        ("combat, zeros kept", "combat_nonzero_instrument",
         f"{T5}/predictions/combat_nonzero_instrument_s0.csv.gz")]
NAMES = ["accuracy", "balacc", "f1_weighted", "macro_f1", "micro_f1"]


def row(key):
    return p1 if key == "P1" else runs.loc[key]


def metrics(cm):
    """accuracy, balanced accuracy, weighted F1, macro F1, micro F1 of confusion matrices (.., k, k)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    true, pred = cm.sum(-1), cm.sum(-2)
    n = true.sum(-1)
    f1 = 2 * tp / np.maximum(true + pred, 1)
    recall = tp / np.maximum(true, 1)
    present, seen = true > 0, (true + pred) > 0
    acc = tp.sum(-1) / n
    return np.stack([acc, (recall * present).sum(-1) / present.sum(-1), (f1 * true).sum(-1) / n,
                     (f1 * seen).sum(-1) / seen.sum(-1), acc], axis=-1)


first = pd.read_csv(ARMS[0][2])
first = first[first.scored]
classes = sorted(first.region.unique())
projects = pd.read_csv("outputs/round6/compendium/folds_groupkfold10.csv").set_index("sample").project
proj, names = pd.factorize(projects.loc[first["sample"]].values)
rng = np.random.default_rng(0)
draws = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
                  for _ in range(2000)])
point, boot = {}, {}
for label, key, path in ARMS:
    d = pd.read_csv(path)
    d = d[d.scored]
    assert (d["sample"].values == first["sample"].values).all()
    t = pd.Categorical(d.region, classes).codes
    y = pd.Categorical(d.pred, classes).codes
    assert (y >= 0).all()
    per = np.zeros((len(names), len(classes), len(classes)))
    np.add.at(per, (proj, t, y), 1)
    point[key] = metrics(per.sum(0))
    boot[key] = metrics(np.tensordot(draws, per, axes=1))
    for i, m in enumerate(NAMES):   # the saved CSVs are rounded to 4 digits
        assert abs(point[key][i] - row(key)[f"lopo_{m}"]) < 6e-5, (key, m)

print(f"{len(names)} projects, {len(first):,} scored samples\n")
head = "| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |"
rule = "|---|---|---|---|---|---|"
print(head, rule, sep="\n")
for label, key, _ in ARMS:
    sd = boot[key].std(0, ddof=1)
    print(f"| {label} | " + " | ".join(f"{point[key][i]:.3f} ± {sd[i]:.3f}" for i in range(5)) + " |")
print("\n" + head, rule, sep="\n")
for label, key, _ in ARMS:
    print(f"| {label} | " + " | ".join(f"{row(key)[f'mixed_{m}']:.3f}" for m in NAMES) + " |")
print("\n| Arm | Study control | Study, balanced | Instrument control | Instrument, balanced |",
      "|---|---|---|---|---|", sep="\n")
for label, key, _ in ARMS:
    r = row(key)
    inst = ["n/a", "n/a"] if key == "P1" else [f"{r.instrument_fp_acc:.3f}", f"{r.instrument_fp_bacc:.3f}"]
    print(f"| {label} | {r.study_control_acc:.3f} | {r.study_control_balacc:.3f} | {inst[0]} | {inst[1]} |")
print("\n| Arm (DEBIAS-M's own classifier) | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | "
      "Micro F1 |", "|---|---|---|---|---|---|", sep="\n")
for label, key, _ in ARMS:
    if key.startswith("debiasm"):
        print(f"| {label} | " + " | ".join(f"{runs.loc[key][f'head_{m}']:.3f}" for m in NAMES) + " |")
print("\n| Arm | Δ region balanced vs A | Δ instrument, balanced vs A | Δ region balanced vs CLR | "
      "Δ instrument, balanced vs CLR |", "|---|---|---|---|---|", sep="\n")
for label, key, _ in ARMS:
    if key in ("raw", "P1", "raw_clr"):
        continue
    cells = [label]
    for ref in ["raw", "raw_clr"]:
        diff = boot[key][:, 1] - boot[ref][:, 1]
        cells.append(f"{point[key][1] - point[ref][1]:+.3f} ± {diff.std(ddof=1):.3f}")
        cells.append(f"{row(key).instrument_fp_bacc - row(ref).instrument_fp_bacc:+.3f}")
    print("| " + " | ".join(cells) + " |")
