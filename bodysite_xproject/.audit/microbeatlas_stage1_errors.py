"""Where the majority-site errors of the MicrobeAtlas stage 1 sit (main variant), from its contingency table.

Run from bodysite_xproject/:  python -I .audit/microbeatlas_stage1_errors.py > .audit/microbeatlas_stage1_errors.out.txt
Ties in the majority go to the larger site overall, as in experiments/project_region_analysis.py.
"""
import json

import pandas as pd

base = "resultados_microbeatlas_projeto_sitio/main/"
ct = pd.read_csv(base + "contingency_table.csv", index_col=0)
sites = list(ct.columns)
order = ct.sum().sort_values(ascending=False).index.tolist()          # larger site first, for ties
maj = ct[order].idxmax(axis=1)
n = ct.sum(axis=1)
err = n - ct[order].max(axis=1)
mixed = (ct > 0).sum(axis=1) > 1
print(f"runs {int(n.sum()):,}; projects {len(ct):,}; errors (runs off the project majority) {int(err.sum()):,}")
print(f"mixed projects {int(mixed.sum())}; runs in them {int(n[mixed].sum()):,} ({n[mixed].sum() / n.sum():.1%}); "
      f"errors in single-site projects {int(err[~mixed].sum())}")
top = err.sort_values(ascending=False).head(8)
print("\nProjects with most runs off their majority site (project, runs, off-majority, majority site, share of all errors):")
for p, e in top.items():
    print(f"  {p:12s} {int(n[p]):6,} {int(e):6,}  {maj[p]:16s} {e / err.sum():.1%}")
print(f"top 5 hold {top.head(5).sum() / err.sum():.1%} of the errors; top 8 hold {top.sum() / err.sum():.1%}")
big = n.sort_values(ascending=False).head(5)
print("\nFive largest projects (runs, share of all runs, mixed?):",
      {p: (int(v), f"{v / n.sum():.1%}", bool(mixed[p])) for p, v in big.items()})
nas = ct["Nasal"]
print(f"\nNasal runs {int(nas.sum()):,}; in projects where Nasal is the majority "
      f"{int(nas[maj == 'Nasal'].sum()):,} ({nas[maj == 'Nasal'].sum() / nas.sum():.1%}); majority-Nasal projects {(maj == 'Nasal').sum()}")
s = json.load(open(base + "summary.json"))
u = s["step4_uncertainty_coefficient"]
print("\nsummary.json step 4:", {k: u[k] for k in u if not isinstance(u[k], (list, dict))})
