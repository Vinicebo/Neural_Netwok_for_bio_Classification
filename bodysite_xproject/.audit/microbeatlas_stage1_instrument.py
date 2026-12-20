"""MicrobeAtlas stage 1, instrument block: how much the instrument tells about the body site.

Uses audit() of experiments/instrument_correction_hmc.py, the same definitions as the Compendium audit
(instrument family from instrument_family(), U = I(F;S)/H(S), 1,000 permutations). Main variant only.
Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python -I .audit/microbeatlas_stage1_instrument.py data/microbeatlas/labelled_main.csv.gz \
        resultados_microbeatlas_projeto_sitio/instrument "$(pwd)" > .audit/microbeatlas_stage1_instrument.out.txt
"""
import sys
from pathlib import Path

import pandas as pd

inp, out, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / "experiments"))
sys.path.insert(0, str(root))
import instrument_correction_hmc as h  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(inp, dtype=str, keep_default_na=False)
assert len(d) == 431854
meta = pd.DataFrame({"project": d.project, "region": d.site, "instrument_family": d.instrument_family,
                     "instrument_model": d.instrument_model.where(d.instrument_model != "", "Unspecified")})
# 'region' here is the body site; the audit's column names are kept so the Compendium definitions are reused as they are
conf = h.audit(meta, str(out), 1000)
per_proj = meta.groupby("project").instrument_family.nunique()
print(f"\nProjects with one instrument family: {(per_proj == 1).sum():,} of {len(per_proj):,} "
      f"({100 * (per_proj == 1).mean():.1f}%)")
share = meta.groupby("project").size()
one = per_proj[per_proj == 1].index
print(f"Runs in projects with one family: {100 * share[one].sum() / len(meta):.1f}%")
