"""Load and assemble the dataset.

Two sources (`config.yaml: source`):
  - existing_phylum -- the phylum table already in the repo (real, multi-study,
    but "project" is a coarse accession-prefix proxy -- see harmonize.py).
  - prime -- the PRIME database (primedb.sjtu.edu.cn), which provides a real
    BioProject/study_id per sample -- see ingest_prime.py.

Both loaders return raw taxon read counts; normalization (none/relative/
rarefy) is applied here, uniformly, after loading.
"""
import numpy as np
import pandas as pd

from harmonize import harmonize_site_column, project_id


def _load_existing_phylum(config):
    df = pd.read_csv(config["features_path"])
    meta_cols = config["meta_cols"]
    sid = config["sample_id_col"]
    bsite = config["body_site_col"]

    taxa = [c for c in df.columns if c not in meta_cols]
    X = df[taxa].astype(float)

    # drop empty samples (zero total counts)
    keep = X.sum(axis=1) > 0
    dropped = int((~keep).sum())
    df, X = df[keep].reset_index(drop=True), X[keep].reset_index(drop=True)

    site_std, unmapped = harmonize_site_column(df[bsite])
    if unmapped:
        top = sorted(unmapped.items(), key=lambda kv: -kv[1])[:10]
        print(f"[data] {sum(unmapped.values())} samples had an unmapped {bsite} "
              f"(-> 'Other'); top unmapped terms: {top}")

    meta = pd.DataFrame({
        "sample_id": df[sid].values,
        "site_std": site_std.values,
        "project": df[sid].map(project_id).values,  # accession-prefix proxy, no real study_id here
    })
    print(f"[data] {len(meta)} samples ({dropped} empty dropped) | "
          f"{X.shape[1]} taxa | {meta.project.nunique()} projects (accession proxy)")
    return X.reset_index(drop=True), meta


def rarefy(X, depth, random_state=42):
    """Classic rarefaction: subsample each row without replacement down to
    `depth` total counts. Rows below `depth` are dropped (standard practice
    -- they can't be rarefied up). Returns (X_rarefied, kept_row_positions)."""
    rng = np.random.default_rng(random_state)
    arr = X.to_numpy()
    totals = arr.sum(axis=1)
    keep = totals >= depth
    kept_rows = np.where(keep)[0]

    out = np.zeros((len(kept_rows), arr.shape[1]), dtype=np.int64)
    for out_i, row_i in enumerate(kept_rows):
        out[out_i] = rng.multivariate_hypergeometric(arr[row_i].astype(np.int64), depth)

    dropped = int((~keep).sum())
    print(f"[data] rarefy to depth={depth}: kept {len(kept_rows)}/{len(arr)} samples "
          f"({dropped} below depth dropped)")
    return pd.DataFrame(out, columns=X.columns), kept_rows


def load_dataset(config):
    """Returns (X_df, meta_df):
    X_df    -- samples x taxa (raw counts, unless normalization=relative)
    meta_df -- columns: sample_id, site_std, project
    """
    src = config.get("source", "existing_phylum")
    if src == "existing_phylum":
        X, meta = _load_existing_phylum(config)
    elif src == "prime":
        from ingest_prime import load_prime
        X, meta = load_prime(config)
    else:
        raise NotImplementedError(
            f"source '{src}' not wired yet. Add an ingest adapter (e.g. Qiita/redbiom) "
            f"that returns the same (features, metadata) shape."
        )

    norm = config.get("normalization", "none")
    if norm == "relative":
        X = X.div(X.sum(axis=1), axis=0).fillna(0.0)
    elif norm == "rarefy":
        depth = config.get("rarefy_depth")
        if not depth:
            raise ValueError("normalization: rarefy requires config.yaml: rarefy_depth to be set")
        X, kept_rows = rarefy(X, depth, config.get("random_state", 42))
        meta = meta.iloc[kept_rows].reset_index(drop=True)
    elif norm != "none":
        raise ValueError(f"Unknown normalization: {norm} (expected none | relative | rarefy)")

    row_sums = X.sum(axis=1)
    sums_to_one = bool(np.allclose(row_sums, 1.0, atol=1e-6))
    print(f"[data] normalization={norm} | rows sum to 1? {sums_to_one} | "
          f"depth (row-sum) mean={row_sums.mean():.1f} median={row_sums.median():.1f} "
          f"std={row_sums.std():.1f} min={row_sums.min():.1f} max={row_sums.max():.1f}")

    return X.reset_index(drop=True), meta.reset_index(drop=True)
