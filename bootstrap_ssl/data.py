"""Data loading, cleaning, normalization and pool construction.

See plano_bootstrap_selftraining.md (S:6.2) for the full spec. The dataset is
Positive-Unlabeled: `label=1` samples are named/labeled (positives), `label=0`
samples are the unlabeled pool.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

ZERO_SUM_EPS = 1e-9


def load(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the features CSV for the configured granularity and the labels CSV."""
    features_path = (
        config["features_phylum"] if config["feature_level"] == "phylum" else config["features_genus"]
    )
    features_df = pd.read_csv(features_path)
    labels_df = pd.read_csv(config["labels_path"])
    return features_df, labels_df


def _sample_key_for(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    if "Sample" in df.columns:
        return "Sample"
    if "Sample_ID" in df.columns:
        return "Sample_ID"
    raise KeyError(f"Could not find a sample key column in {list(df.columns)}")


def merge_and_clean(
    features_df: pd.DataFrame, labels_df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Join features + labels on the sample key, drop zero-sum samples, and
    split metadata columns from taxon count columns.

    Returns (X, y_islabeled, groups, meta):
      X           taxon counts, one row per surviving sample
      y_islabeled 1 = named/labeled, 0 = unnamed/unlabeled pool
      groups      Body_Site per sample (for grouped/stratified holdout splits)
      meta        retained metadata columns (Sample_ID, Body_Site, Phenotype, Label)
    """
    feat_key = _sample_key_for(features_df, config["sample_key"])
    label_key = _sample_key_for(labels_df, "Sample")

    features_df = features_df.rename(columns={feat_key: "Sample_ID"})
    labels_df = labels_df.rename(columns={label_key: "Sample_ID"})

    merged = features_df.merge(labels_df[["Sample_ID", "label"]], on="Sample_ID", how="inner")

    meta_cols = [c for c in config.get("meta_cols", []) if c in merged.columns and c != config["sample_key"]]
    meta_cols = list(dict.fromkeys(["Sample_ID", *meta_cols]))
    non_taxon_cols = set(meta_cols) | {"label"}
    taxon_cols = [c for c in merged.columns if c not in non_taxon_cols]

    X = merged[taxon_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    totals = X.sum(axis=1)
    keep_mask = (totals > ZERO_SUM_EPS).values
    n_dropped = int((~keep_mask).sum())
    if n_dropped:
        logger.info("Dropping %d samples with zero total counts", n_dropped)

    X = X.loc[keep_mask].reset_index(drop=True)
    merged = merged.loc[keep_mask].reset_index(drop=True)

    y_islabeled = merged["label"].astype(int).rename("label")

    group_col = config.get("group_col", "Body_Site")
    if group_col in merged.columns:
        groups = merged[group_col].fillna("Unknown").rename(group_col)
    else:
        # e.g. genus file has no Body_Site of its own; join it in via attach_body_site first.
        groups = pd.Series(["Unknown"] * len(merged), name=group_col)

    meta = merged[[c for c in meta_cols if c in merged.columns]].copy()

    logger.info(
        "Loaded %d samples (%d named / %d unnamed) after cleaning",
        len(merged),
        int((y_islabeled == 1).sum()),
        int((y_islabeled == 0).sum()),
    )
    return X, y_islabeled, groups, meta


def attach_body_site(genus_meta: pd.DataFrame, phylum_meta: pd.DataFrame, key: str = "Sample_ID") -> pd.Series:
    """Join Body_Site from the phylum metadata into genus-level rows (the
    genus file has no Body_Site column of its own)."""
    site_map = phylum_meta.set_index(key)["Body_Site"]
    return genus_meta[key].map(site_map).fillna("Unknown").rename("Body_Site")


def normalize(X: pd.DataFrame, method: str) -> pd.DataFrame:
    """relative: row/sum abundance. clr: log-ratio with pseudocount + centering. none: passthrough."""
    if method == "none":
        return X.astype(float)
    if method == "relative":
        totals = X.sum(axis=1).replace(0, np.nan)
        return X.div(totals, axis=0).fillna(0.0)
    if method == "clr":
        pseudocount = 1e-6
        totals = X.sum(axis=1).replace(0, np.nan)
        rel = X.div(totals, axis=0).fillna(0.0) + pseudocount
        log_rel = np.log(rel)
        return log_rel.sub(log_rel.mean(axis=1), axis=0)
    raise ValueError(f"Unknown normalization method: {method}")


def _safe_stratify_split(index: pd.Index, strata: pd.Series, test_fraction: float, random_state: int):
    """train_test_split(stratify=...) errors when a stratum has < 2 members;
    bucket rare strata together for stratification purposes only."""
    counts = strata.value_counts()
    rare = counts[counts < 2].index
    strat_key = strata.where(~strata.isin(rare), other="__rare__")
    if strat_key.nunique() < 2 or strat_key.value_counts().min() < 2:
        logger.warning("Not enough samples per Body_Site to stratify; falling back to a plain random split")
        return train_test_split(index, test_size=test_fraction, random_state=random_state)
    return train_test_split(index, test_size=test_fraction, random_state=random_state, stratify=strat_key)


@dataclass
class Pools:
    named_train_X: pd.DataFrame
    named_train_y: pd.Series
    named_test_X: pd.DataFrame
    named_test_y: pd.Series
    unnamed_X: pd.DataFrame
    named_train_groups: pd.Series
    named_test_groups: pd.Series
    unnamed_groups: pd.Series


def make_pools(X: pd.DataFrame, y_islabeled: pd.Series, groups: pd.Series, config: dict) -> Pools:
    """Split a holdout from the named (label=1) pool -- stratified + grouped by
    Body_Site -- and keep the rest of named plus the full unnamed (label=0)
    pool for the teacher / self-training loop."""
    named_idx = y_islabeled.index[y_islabeled == 1]
    unnamed_idx = y_islabeled.index[y_islabeled == 0]

    train_idx, test_idx = _safe_stratify_split(
        named_idx, groups.loc[named_idx], config["test_fraction"], config["random_state"]
    )

    pools = Pools(
        named_train_X=X.loc[train_idx].reset_index(drop=True),
        named_train_y=y_islabeled.loc[train_idx].reset_index(drop=True),
        named_test_X=X.loc[test_idx].reset_index(drop=True),
        named_test_y=y_islabeled.loc[test_idx].reset_index(drop=True),
        unnamed_X=X.loc[unnamed_idx].reset_index(drop=True),
        named_train_groups=groups.loc[train_idx].reset_index(drop=True),
        named_test_groups=groups.loc[test_idx].reset_index(drop=True),
        unnamed_groups=groups.loc[unnamed_idx].reset_index(drop=True),
    )

    logger.info(
        "Pools: %d named-train, %d named-test (holdout), %d unnamed",
        len(pools.named_train_X),
        len(pools.named_test_X),
        len(pools.unnamed_X),
    )
    for name, g in [
        ("named_train", pools.named_train_groups),
        ("named_test", pools.named_test_groups),
        ("unnamed", pools.unnamed_groups),
    ]:
        logger.info("  %s Body_Site composition:\n%s", name, g.value_counts().to_string())

    return pools
