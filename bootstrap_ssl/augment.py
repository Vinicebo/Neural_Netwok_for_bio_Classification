"""Weak, shape-preserving augmentation of taxon count matrices.

Used by the self-training loop (selftrain.py) to perturb a batch of unlabeled
samples before the teacher scores them -- see plano_bootstrap_selftraining.md
(S:6.5) and the "Random Samplings of Unlabeled -> Weak" step of the
Simplified Testing diagram.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-9


def weak_augment(X, method: str = "multinomial", strength: float = 0.1, rng: np.random.Generator | None = None):
    """Perturb a counts matrix, preserving its shape (n_samples x n_taxa).

    method: multinomial | dirichlet | clr_noise | dropout
    strength: in [0, 1], 0 = no perturbation.
    """
    rng = rng if rng is not None else np.random.default_rng()
    is_df = isinstance(X, pd.DataFrame)
    arr = X.to_numpy(dtype=float) if is_df else np.asarray(X, dtype=float)

    if method == "multinomial":
        out = _augment_multinomial(arr, strength, rng)
    elif method == "dirichlet":
        out = _augment_dirichlet(arr, strength, rng)
    elif method == "clr_noise":
        out = _augment_clr_noise(arr, strength, rng)
    elif method == "dropout":
        out = _augment_dropout(arr, strength, rng)
    else:
        raise ValueError(f"Unknown augmentation method: {method}")

    if is_df:
        return pd.DataFrame(out, index=X.index, columns=X.columns)
    return out


def _rescale_to_depth(row: np.ndarray, target_depth: float) -> np.ndarray:
    total = row.sum()
    if total <= 0:
        return row
    return row * (target_depth / total)


def _augment_multinomial(arr: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Resample each sample's counts from its own proportions, at a depth
    jittered by +-strength. Mimics sequencing-depth + sampling noise."""
    depths = arr.sum(axis=1)
    out = np.zeros_like(arr)
    for i, row in enumerate(arr):
        depth = depths[i]
        if depth <= 0:
            continue
        probs = row / depth
        jitter = rng.uniform(1.0 - strength, 1.0 + strength) if strength > 0 else 1.0
        new_depth = max(1, int(round(depth * jitter)))
        out[i] = rng.multinomial(new_depth, probs)
    return out


def _augment_dirichlet(arr: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb each sample's proportions with Dirichlet noise centered on the
    original composition, then rescale back to the original depth."""
    depths = arr.sum(axis=1)
    out = np.zeros_like(arr)
    concentration_scale = 1.0 / max(strength, 1e-3) ** 2
    for i, row in enumerate(arr):
        depth = depths[i]
        if depth <= 0:
            continue
        probs = row / depth
        alpha = probs * concentration_scale + _EPS
        perturbed = rng.dirichlet(alpha)
        out[i] = _rescale_to_depth(perturbed, depth)
    return out


def _augment_clr_noise(arr: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise in CLR space, then invert back to counts at the
    original depth (multiplicative/compositional perturbation)."""
    depths = arr.sum(axis=1)
    out = np.zeros_like(arr)
    for i, row in enumerate(arr):
        depth = depths[i]
        if depth <= 0:
            continue
        probs = row / depth + _EPS
        clr = np.log(probs) - np.log(probs).mean()
        noisy_clr = clr + rng.normal(0.0, strength, size=clr.shape)
        back = np.exp(noisy_clr)
        out[i] = _rescale_to_depth(back, depth)
    return out


def _augment_dropout(arr: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly zero out a `strength` fraction of the nonzero taxa per sample
    (simulating stochastic dropout near the limit of detection), then rescale
    the remaining counts back to the original depth."""
    depths = arr.sum(axis=1)
    out = arr.copy()
    for i, row in enumerate(arr):
        depth = depths[i]
        if depth <= 0:
            continue
        nonzero = np.flatnonzero(row > 0)
        if nonzero.size == 0:
            continue
        n_drop = int(round(nonzero.size * strength))
        if n_drop > 0:
            drop_idx = rng.choice(nonzero, size=n_drop, replace=False)
            row = row.copy()
            row[drop_idx] = 0.0
        out[i] = _rescale_to_depth(row, depth)
    return out


def bray_curtis(a: np.ndarray, b: np.ndarray) -> float:
    """Bray-Curtis dissimilarity between two count/abundance vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = a.sum() + b.sum()
    if denom <= 0:
        return 0.0
    return float(np.abs(a - b).sum() / denom)


if __name__ == "__main__":
    # Quick sanity check: weak augmentation should stay close to the original
    # (low Bray-Curtis distance) for a small strength.
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 50, size=(20, 30)).astype(float)
    for method in ("multinomial", "dirichlet", "clr_noise", "dropout"):
        augmented = weak_augment(counts, method=method, strength=0.1, rng=np.random.default_rng(1))
        distances = [bray_curtis(counts[i], augmented[i]) for i in range(counts.shape[0])]
        print(f"{method:12s} shape={augmented.shape} mean Bray-Curtis={np.mean(distances):.4f}")
        assert augmented.shape == counts.shape
        assert np.mean(distances) < 0.3, f"{method} perturbation too strong"
    print("augment.py self-check passed")
