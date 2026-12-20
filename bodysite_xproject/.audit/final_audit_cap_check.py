"""Final audit, 19/12/2026: is the MicrobeAtlas versus Compendium comparison of stage 1 like for like?

The Compendium scored set keeps at most 200 samples per project (a fixed draw, `compendium_model.py --cap 200`,
118 of its 263 projects sit at 200). MicrobeAtlas stage 1 used every labelled run (up to 23,661 per project).
This script puts both on the same footing, in both directions:
  * MicrobeAtlas capped at 200 runs per project, 5 random draws (seeds 0-4), mean +- SD over draws;
  * the Compendium without the cap (every sample of the 7 scored regions in the 93,612-sample pool).
It is a post-hoc diagnostic, not a pre-fixed test. Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python -I .audit/final_audit_cap_check.py > .audit/final_audit_cap_check.out.txt
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def project_majority(df, label):
    ct = pd.crosstab(df.project, df[label])
    order = np.argsort(-ct.sum(0).values, kind="stable")          # ties go to the larger label overall
    maj = pd.Series([ct.columns[order[np.argmax(row[order])]] for row in ct.values], index=ct.index)
    return ct, df.project.map(maj)


def stats(df, label):
    ct, pred = project_majority(df, label)
    y = df[label]
    N = len(df); P = ct.values / N; pj = P.sum(1); rj = P.sum(0); nz = P > 0
    I = (P[nz] * np.log2(P[nz] / np.outer(pj, rj)[nz])).sum()
    H = -(rj[rj > 0] * np.log2(rj[rj > 0])).sum()
    single = (ct.values > 0).sum(1) == 1
    return {"runs": N, "projects": len(ct), "accuracy": (y == pred).mean(),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "f1_weighted": f1_score(y, pred, average="weighted"),
            "macro_f1": f1_score(y, pred, average="macro"), "micro_f1": f1_score(y, pred, average="micro"),
            "U": I / H, "single_label_projects": single.mean(), "runs_in_single_label_projects": ct.values[single].sum() / N,
            "mixed_projects": int((~single).sum()), "mixed_runs_share": 1 - ct.values[single].sum() / N}


ma = pd.read_csv("data/microbeatlas/labelled_main.csv.gz", dtype=str, keep_default_na=False)
meta = pd.read_csv("outputs/round6/compendium/meta.csv")
ids = set(l.strip() for l in open("resultados_projeto_regiao/debiasm_scored_samples.txt", encoding="utf-8") if l.strip())
scored = meta[meta["sample"].isin(ids)]
pool = meta[meta.region.isin(sorted(scored.region.unique()))]
assert len(scored) == 37378 and scored.groupby("project").size().max() == 200

rows = {"MicrobeAtlas, every labelled run": stats(ma, "site"),
        "Compendium, scored set (cap 200, saved draw)": stats(scored, "region"),
        "Compendium, no cap (7 scored regions)": stats(pool, "region")}
draws = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    parts = [g.sample(n=min(200, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in ma.groupby("project")]
    draws.append(stats(pd.concat(parts), "site"))
d = pd.DataFrame(draws)
t = pd.DataFrame(rows).T
cap = d.mean().to_frame("MicrobeAtlas, cap 200 (mean of 5 draws)").T
sd = d.std().to_frame("   SD over the 5 draws").T
out = pd.concat([t, cap, sd])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = out.copy()
for c in fmt.columns:
    fmt[c] = [f"{v:,.0f}" if c in ("runs", "projects", "mixed_projects") and abs(v) > 20 else f"{v:.4f}" for v in out[c]]
print(fmt.to_string())
out.to_csv(".audit/final_audit_cap_check_main.csv", float_format="%.10f")                 # full precision, for the README rows
print("\nMicro F1 equals accuracy (one label per sample). No seeds in the Compendium rows (one saved draw / one pool).")


# ---- instrument rows of the roteiro table, on the same footing (Compendium: saved 37,378 draw; MicrobeAtlas: cap 200) ----
def mi(df, a, b):
    ct = pd.crosstab(df[a], df[b]); P = ct.values / ct.values.sum()
    pa = P.sum(1); pb = P.sum(0); nz = P > 0
    I = (P[nz] * np.log2(P[nz] / np.outer(pa, pb)[nz])).sum()
    return I, -(pb[pb > 0] * np.log2(pb[pb > 0])).sum(), -(pa[pa > 0] * np.log2(pa[pa > 0])).sum()


def inst(df, label):
    I, Hl, _ = mi(df, "instrument_family", label)
    Ip, Hf, _ = mi(df, "project", "instrument_family")      # U(family | project) = I / H(family)
    nf = df.groupby("project").instrument_family.nunique()
    one = nf == 1
    return {"families": df.instrument_family.nunique(), "MiSeq_share": (df.instrument_family == "MiSeq").mean(),
            "U_label_given_family": I / Hl, "U_family_given_project": Ip / Hf,
            "projects_one_family": one.mean(), "runs_in_one_family_projects": df.project.map(one).mean()}


comp_inst = pd.read_csv("out_hmc_instrument_37378/analysed_samples.csv")
ma_i = ma.rename(columns={"site": "label"}); comp_i = comp_inst.rename(columns={"region": "label"})
ma_unc = inst(ma_i, "label")
caps = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    parts = [g.sample(n=min(200, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in ma_i.groupby("project")]
    caps.append(inst(pd.concat(parts), "label"))
tab = pd.DataFrame({"Compendium, scored set (cap 200)": inst(comp_i, "label"),
                    "MicrobeAtlas, every labelled run": ma_unc,
                    "MicrobeAtlas, cap 200 (mean of 5 draws)": pd.DataFrame(caps).mean().to_dict(),
                    "   SD over the 5 draws": pd.DataFrame(caps).std().to_dict()}).T
tab.to_csv(".audit/final_audit_cap_check_instrument.csv", float_format="%.10f")           # full precision, for the README rows
print("\nInstrument rows on the same footing")
print(tab.round(4).to_string())
