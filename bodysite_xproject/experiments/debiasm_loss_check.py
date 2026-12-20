"""Check that debiasm_compendium.FastDebiasM gives the package's PL_DEBIASM loss and gradients.

Uses the 30-project smoke subset of the Compendium, random batch weights and classifier, and
compares training_step loss and the gradient of every parameter. Also times one step of each.

Run with the DEBIAS-M environment, from bodysite_xproject/:
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_loss_check.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from debiasm.torch_functions import PL_DEBIASM  # noqa: E402
from debiasm_compendium import FastDebiasM  # noqa: E402


def main(n_projects=30):
    data = Path("outputs/round6/compendium")
    counts = sp.load_npz(data / "counts.npz")
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    rng = np.random.default_rng(0)
    known = meta[meta.region != "unknown"].project.unique()
    keep = meta.project.isin(rng.choice(known, n_projects, replace=False)).values
    X = counts[keep].toarray().astype(np.float32)
    X = X[X.sum(1) > 0][:4000]
    b = pd.factorize(meta[keep].project.values[:len(X)])[0]
    b = pd.factorize(b)[0].astype(np.float32)
    Xb = torch.tensor(np.column_stack([b, X]).astype(np.float32))
    y = torch.tensor(rng.integers(0, 4, len(Xb)))
    nb = len(np.unique(b))
    sim = 1e4 / (nb * (nb - 1) / 2 * X.shape[1])

    torch.manual_seed(0)
    orig = PL_DEBIASM(X=Xb, batch_sim_strength=sim, input_dim=X.shape[1], num_classes=4)
    fast = FastDebiasM(X=Xb, batch_sim_strength=sim, input_dim=X.shape[1], num_classes=4)
    with torch.no_grad():
        w = torch.randn_like(orig.batch_weights) * 0.5
        orig.batch_weights.copy_(w)
        fast.batch_weights.copy_(w)
        fast.linear.load_state_dict(orig.linear.state_dict())

    out = {}
    for name, m in [("orig", orig), ("fast", fast)]:
        m.zero_grad()
        t0 = time.time()
        loss = m.training_step((Xb, y), 0)["loss"]
        loss.backward()
        out[name] = (loss.item(), {k: p.grad.clone() for k, p in m.named_parameters()},
                     time.time() - t0)
    lo, go, to = out["orig"]
    lf, gf, tf = out["fast"]
    print(f"{nb} projects, {len(Xb)} samples")
    print(f"loss  orig={lo:.8f} fast={lf:.8f} rel.diff={abs(lo - lf) / abs(lo):.2e}")
    for k in go:
        rel = ((go[k] - gf[k]).norm() / go[k].norm().clamp_min(1e-30)).item()
        print(f"grad  {k:15s} rel.diff={rel:.2e}")
    print(f"time per step  orig={to:.2f}s fast={tf:.3f}s")


if __name__ == "__main__":
    main()
