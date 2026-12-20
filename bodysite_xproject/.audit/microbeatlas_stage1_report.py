"""MicrobeAtlas stage 1, step 3: the numbers to quote, recomputed from the saved contingency tables.

Reads resultados_microbeatlas_projeto_sitio/<variant>/ (written by experiments/project_region_analysis.py),
recomputes every statistic independently from contingency_table.csv, asserts that it agrees with
summary.json, and adds the weighted-F1 SD (the script's bootstrap does not report it). Run from
bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python .audit/microbeatlas_stage1_report.py > .audit/microbeatlas_stage1_report.out.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import project_region_analysis as pra  # noqa: E402

BASE = ROOT / "resultados_microbeatlas_projeto_sitio"
NB = 10000


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: recomputed {a!r} differs from the saved {b!r}"


rows, sites = [], None
for variant in ["main", "no_placeholder", "no_prime_overlap", "six_sites"]:
    S = json.load(open(BASE / variant / "summary.json", encoding="utf-8"))
    T = pd.read_csv(BASE / variant / "contingency_table.csv", index_col=0)
    tab = T.to_numpy().astype(float)
    n = tab.sum()
    assert (int(n), tab.shape[0], tab.shape[1]) == (S["n_samples"], S["n_projects"], S["n_regions"])
    single = (tab > 0).sum(axis=1) == 1
    s2 = S["step2_single_region"]
    assert int(single.sum()) == s2["projects_single_region"]
    close(100 * single.mean(), s2["pct_projects_single_region"], 1e-9, "single pct")
    close(100 * tab[single].sum() / n, s2["pct_samples_in_single_region_projects"], 1e-9, "single samples pct")
    m = pra.majority_prediction_metrics(tab)
    s3 = S["step3_majority_region_prediction"]
    for k in ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1"):
        close(m[k], s3[k], 1e-12, k)
    h = pra.entropy_bits(tab.sum(axis=0))
    i = pra.mutual_information_bits(tab)
    s4 = S["step4_uncertainty_coefficient"]
    close(i / h, s4["U_R_given_P"], 1e-12, "U")
    close(h, s4["H_R_bits"], 1e-12, "H")
    close(tab.sum(axis=0).max() / n, s3["baseline_majority_class_accuracy"], 1e-12, "constant guess")
    # bootstrap over projects, seed 1 as the script uses (seed 0 + 1), plus weighted F1
    rng = np.random.default_rng(1)
    dr = {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "U")}
    for _ in range(NB):
        t = tab[rng.integers(0, tab.shape[0], tab.shape[0])]
        t = t[:, t.sum(axis=0) > 0]
        mm = pra.majority_prediction_metrics(t)
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
            dr[k].append(mm[k])
        dr["U"].append(pra.mutual_information_bits(t) / pra.entropy_bits(t.sum(axis=0)))
    sd = {k: float(np.std(v, ddof=1)) for k, v in dr.items()}
    saved = {k: s3["bootstrap_over_projects"][k]["sd"] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
    saved["U"] = s4["bootstrap_over_projects"]["sd"]
    for k, v in saved.items():
        close(sd[k], v, 0.001, f"bootstrap SD {k} against the saved one")
    p = s4["permutation"]
    assert p["n_permutations"] == 10000
    rows.append(dict(
        variant=variant, runs=int(n), projects=tab.shape[0], labels=tab.shape[1],
        single=int(single.sum()), single_pct=100 * single.mean(), runs_in_single_pct=100 * tab[single].sum() / n,
        mixed=int((~single).sum()), mixed_runs=int(tab[~single].sum()),
        acc=m["accuracy"], bal=m["balanced_accuracy"], wf1=m["weighted_f1"], mf1=m["macro_f1"], sd=sd,
        const=s3["baseline_majority_class_accuracy"], const_region=s3["baseline_majority_class_region"],
        chance=1 / tab.shape[1], H=h, I=i, U=i / h, ciU=s4["bootstrap_over_projects"]["ci95"],
        u_null_mean=p["U_null_mean"], u_null_max=p["U_null_max"], p_u=p["p_value_U"],
        acc_null=p["accuracy_null_mean"], bal_null=p["balanced_accuracy_null_mean"],
    ))
    if variant == "main":
        sites = pd.read_csv(BASE / variant / "region_summary.csv")
        sizes = tab.sum(axis=1)
        top = pd.Series(sizes, index=T.index).sort_values(ascending=False)
        print(f"main: largest projects by labelled runs: {top.head(5).round(0).astype(int).to_dict()}; "
              f"share of the largest {top.iloc[0] / n:.3f}; projects with >= 40 runs {(sizes >= 40).sum()}")
        big = sizes >= 40
        print(f"main: projects with >= 40 labelled runs: {big.sum()}; single-site among them {single[big].sum()} "
              f"({100 * single[big].mean():.1f}%)")

print("\nAll recomputed values agree with summary.json (point values to 1e-12, bootstrap SDs to 0.001).\n")
print("## Majority-site prediction from the project (five metrics, mean +- bootstrap SD over projects, 10,000 draws)")
print("| Variant | Runs | Projects | Labels | Accuracy | Balanced accuracy | F1 weighted | Macro F1 | Micro F1 |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    s = r["sd"]
    print(f"| {r['variant']} | {r['runs']:,} | {r['projects']:,} | {r['labels']} | {r['acc']:.3f} +- {s['accuracy']:.3f} | "
          f"{r['bal']:.3f} +- {s['balanced_accuracy']:.3f} | {r['wf1']:.3f} +- {s['weighted_f1']:.3f} | "
          f"{r['mf1']:.3f} +- {s['macro_f1']:.3f} | {r['acc']:.3f} +- {s['accuracy']:.3f} |")
print("\n## Single-site projects, constant guess, uncertainty coefficient and permutation")
print("| Variant | Single-site projects | Runs in them | Mixed projects (runs) | Constant guess acc | Chance bal | H(S) bits | I bits | U (SD) | U 95% | Null U mean / max | p (10,000) | Null acc / bal |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['variant']} | {r['single']:,} of {r['projects']:,} ({r['single_pct']:.1f}%) | {r['runs_in_single_pct']:.1f}% | "
          f"{r['mixed']} ({r['mixed_runs']:,}) | {r['const']:.3f} ({r['const_region']}) | {r['chance']:.3f} | {r['H']:.3f} | {r['I']:.3f} | "
          f"{r['U']:.3f} ({r['sd']['U']:.3f}) | {r['ciU'][0]:.3f} to {r['ciU'][1]:.3f} | {r['u_null_mean']:.3f} / {r['u_null_max']:.3f} | "
          f"{r['p_u']:.4f} | {r['acc_null']:.3f} / {r['bal_null']:.3f} |")
print("\n## Per site, main variant (project majority site as the prediction)")
print(sites.round(3).to_string(index=False))
print("\nCompendium, for comparison (README 'Project x region'): 253 of 263 single-region (96.2%), accuracy 0.992, "
      "balanced 0.978, U 0.983, constant guess 0.665 and 0.143.")
