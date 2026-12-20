"""Behaviour check of the zero-preserving corrections of instrument_correction_hmc.py.

Run from bodysite_xproject/:
    python .audit/t5_nonzero_check.py <path of the script before the change>

On the full frozen design it checks, with one fit on all samples:
  1. zeros keep their uncorrected CLR value;
  2. after centring, each instrument's mean over its non-zero counts equals the global one;
  3. after combat, so does its sd;
  4. taxa with < min_n non-zeros of an instrument are untouched for it;
  5. center/combat that do correct zeros give the same matrix as the script before the change.
"""
import importlib.util
import sys

import numpy as np

sys.path[:0] = [".", "experiments"]
import instrument_correction_hmc as new  # noqa: E402

spec = importlib.util.spec_from_file_location("old", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

X, meta, folds = new.load_design(False)
inst = meta.instrument_family.values
Z = new.clr(X)
nz = X > 0
print(f"samples {X.shape[0]:,}, genera {X.shape[1]:,}, share of zeros {float((~nz).mean()):.3f}")

global_mu = Z.sum(0, where=nz, dtype=np.float64) / np.maximum(nz.sum(0), 1)
global_sd = np.sqrt(((Z - global_mu.astype(np.float32)) ** 2).sum(0, where=nz, dtype=np.float64)
                    / np.maximum(nz.sum(0), 1))
failed = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        failed.append(name)


for scale, method in [(False, "center_nonzero_instrument"), (True, "combat_nonzero_instrument")]:
    t = new.BatchLocScale(**new.LOC_SCALE[method]).fit(X, inst)
    C = t.transform(X, inst)
    check(f"{method}: zeros untouched", np.array_equal(C[~nz], Z[~nz]),
          f"{int((C[~nz] != Z[~nz]).sum())} zero entries changed")
    check(f"{method}: something is corrected", bool((C[nz] != Z[nz]).any()),
          f"{float((C[nz] != Z[nz]).mean()):.3f} of the non-zero entries moved")
    gap_mu = gap_sd = 0.0
    pairs, skipped_ok = 0, True
    for b in t.stats:
        m = inst == b
        n = nz[m].sum(0)
        use = n >= t.min_n
        pairs += int(use.sum())
        mu = C[m].sum(0, where=nz[m], dtype=np.float64) / np.maximum(n, 1)
        gap_mu = max(gap_mu, float(np.abs(mu - global_mu)[use].max()))
        if scale:
            sd = np.sqrt(((C[m] - mu.astype(np.float32)) ** 2).sum(0, where=nz[m], dtype=np.float64)
                         / np.maximum(n, 1))
            gap_sd = max(gap_sd, float(np.abs(sd - global_sd)[use].max()))
        skipped_ok &= np.array_equal(C[m][:, ~use], Z[m][:, ~use])
    check(f"{method}: non-zero means match", gap_mu < 1e-3,
          f"largest gap {gap_mu:.2e} over {pairs} instrument x taxon pairs")
    if scale:
        check(f"{method}: non-zero sds match", gap_sd < 1e-3, f"largest gap {gap_sd:.2e}")
    check(f"{method}: rare taxa untouched", bool(skipped_ok), f"min_n = {t.min_n}")

for scale, method in [(False, "center_instrument"), (True, "combat_instrument")]:
    a = old.BatchLocScale(scale=scale).fit(X, inst).transform(X, inst)
    b = new.BatchLocScale(**new.LOC_SCALE[method]).fit(X, inst).transform(X, inst)
    check(f"{method}: same matrix as before the change", np.array_equal(a, b),
          f"largest gap {float(np.abs(a - b).max()):.2e}")

sys.exit(f"failed: {failed}" if failed else 0)
