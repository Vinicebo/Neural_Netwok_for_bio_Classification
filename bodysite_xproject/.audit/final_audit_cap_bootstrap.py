"""Final audit, 19/12/2026, part 2: bootstrap SD over projects for the like-for-like rows of the cap check.

`final_audit_cap_check.py` gave point values with a cap (MicrobeAtlas capped at 200 runs per project, 5 draws;
the Compendium without the cap). The standing rule for a number computed once is the SD of a bootstrap over
projects (`project_bootstrap` of `experiments/project_region_analysis.py`, 10,000 draws). This script adds it,
and checks itself against two numbers already in the README (Compendium scored set U 0.983 SD 0.006;
MicrobeAtlas every run U 0.843 SD 0.038). Post-hoc diagnostic, not a pre-fixed test. Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python -I .audit/final_audit_cap_bootstrap.py > .audit/final_audit_cap_bootstrap.out.txt
"""
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from experiments.project_region_analysis import project_bootstrap, majority_prediction_metrics, mutual_information_bits, entropy_bits

N_BOOT = 10_000


def table_of(df, label):
    ct = pd.crosstab(df.project, df[label])
    order = np.argsort(-ct.sum(0).values, kind="stable")           # columns largest first, as the script does
    return ct.values[:, order]


def boot_all(table, n_boot, seed):
    """SD over projects of five statistics in ONE loop. Same resampling as `project_bootstrap` (same rng calls, same
    table handling), plus weighted F1, which `project_bootstrap` does not return."""
    rng = np.random.default_rng(seed)
    n_proj = table.shape[0]
    acc, bal, wf1, mac, uu = [], [], [], [], []
    for _ in range(n_boot):
        t = table[rng.integers(0, n_proj, n_proj)]
        t = t[:, t.sum(axis=0) > 0]
        m = majority_prediction_metrics(t)
        acc.append(m["accuracy"]); bal.append(m["balanced_accuracy"]); wf1.append(m["weighted_f1"]); mac.append(m["macro_f1"])
        uu.append(mutual_information_bits(t) / entropy_bits(t.sum(axis=0)))
    sd = lambda v: float(np.std(v, ddof=1))
    return {"accuracy": sd(acc), "balanced_accuracy": sd(bal), "weighted_f1": sd(wf1), "macro_f1": sd(mac), "U": sd(uu)}


def row(table):
    m = majority_prediction_metrics(table)
    b = boot_all(table, N_BOOT, 1)
    n = table.sum(); single = (table > 0).sum(axis=1) == 1
    return {"runs": n, "projects": table.shape[0],
            "accuracy": m["accuracy"], "acc_sd": b["accuracy"],
            "balanced": m["balanced_accuracy"], "bal_sd": b["balanced_accuracy"],
            "wf1": m["weighted_f1"], "wf1_sd": b["weighted_f1"],
            "macro": m["macro_f1"], "macro_sd": b["macro_f1"],
            "U": mutual_information_bits(table) / entropy_bits(table.sum(axis=0)), "U_sd": b["U"],
            "single_projects": int(single.sum()), "single_pct": single.mean(),
            "runs_in_single": table[single].sum() / n, "mixed_projects": int((~single).sum()),
            "mixed_share": 1 - table[single].sum() / n}


ma = pd.read_csv("data/microbeatlas/labelled_main.csv.gz", dtype=str, keep_default_na=False)
meta = pd.read_csv("outputs/round6/compendium/meta.csv")
ids = set(l.strip() for l in open("resultados_projeto_regiao/debiasm_scored_samples.txt", encoding="utf-8") if l.strip())
scored = meta[meta["sample"].isin(ids)]
pool = meta[meta.region.isin(sorted(scored.region.unique()))]
assert len(scored) == 37378 and len(pool) == 78279

_t = table_of(scored, "region")
_a, _b = boot_all(_t, 200, 1), project_bootstrap(_t, 200, 1)
for k in ("accuracy", "balanced_accuracy", "macro_f1", "U"):
    assert abs(_a[k] - _b[k]["sd"]) < 1e-12, k                       # the one-loop version draws the same projects
print("self-check against project_bootstrap (200 draws): ok\n")

rows = {"Compendium, scored set (cap 200)": row(table_of(scored, "region")),
        "Compendium, no cap": row(table_of(pool, "region")),
        "MicrobeAtlas, every labelled run": row(table_of(ma, "site"))}
caps = []
for seed in range(5):                                              # same draws as final_audit_cap_check.py
    rng = np.random.default_rng(seed)
    parts = [g.sample(n=min(200, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in ma.groupby("project")]
    caps.append(row(table_of(pd.concat(parts), "site")))
c = pd.DataFrame(caps)
rows["MicrobeAtlas, cap 200 (mean of 5 draws)"] = c.mean().to_dict()
t = pd.DataFrame(rows).T
t.to_csv(".audit/final_audit_cap_bootstrap.csv", float_format="%.10f")          # full precision, for the README rows
c.to_csv(".audit/final_audit_cap_bootstrap_draws.csv", float_format="%.10f")
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(t.round(4).T.to_string())
print("\nMicrobeAtlas cap 200, the 5 draws one by one")
print(c.round(4).T.to_string())

# gaps in U to the Compendium rows, SD of a difference of two independent databases = sqrt(sd1^2 + sd2^2)
print("\nGap in U (Compendium minus MicrobeAtlas), with the SD of the difference")
for comp in ("Compendium, scored set (cap 200)", "Compendium, no cap"):
    for ma_row in ("MicrobeAtlas, cap 200 (mean of 5 draws)", "MicrobeAtlas, every labelled run"):
        g = t.loc[comp, "U"] - t.loc[ma_row, "U"]; sd = np.hypot(t.loc[comp, "U_sd"], t.loc[ma_row, "U_sd"])
        print(f"{comp:36s} - {ma_row:42s}: {g:.4f}  (SD {sd:.4f}, {g/sd:.1f} SD)")
