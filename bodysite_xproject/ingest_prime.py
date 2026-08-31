"""Ingestion adapter for the PRIME database (source: prime in config.yaml).

PRIME: 16S rRNA microbiome database with uniform bioinformatic processing
(SILVA 138.2 / Greengenes2 2024.09) and curated metadata -- ~53k samples /
111 studies / 93 body sites / 101 phenotypes. https://primedb.sjtu.edu.cn
Reference: Nucleic Acids Research 2026, https://academic.oup.com/nar/article/54/D1/D255/8307359

API confirmed live against the server (no auth/rate limit enforced):
  - Bulk abundance table (all samples, one taxonomic rank):
      GET /api/v1/abundances/cache/:db/:rank/:type -> CSV attachment
      db in {silva, gg}; rank in {phylum, class, order, family, genus,
      species}; type in {absolute, relative}. We use db=silva, rank=phylum,
      type=absolute (raw read counts) per the plan.
  - Sample metadata (BioProject/Body_Site/Phenotype/...), batched:
      POST /api/v1/metadatas/sample {"runs": [...]}  (tested fine at 1000/call)
    There is no bulk "all metadata" cache endpoint, so this is paginated and
    the combined result is cached locally.

Both responses are cached under `prime.cache_dir` so repeat runs are instant
and don't re-hit the API.
"""
from pathlib import Path

import pandas as pd
import requests

from harmonize import harmonize_site_column

BASE_URL_DEFAULT = "https://primedb.sjtu.edu.cn/api/v1"


def fetch_abundance_table(cache_dir, db="silva", rank="phylum", type_="absolute",
                          base_url=BASE_URL_DEFAULT, timeout=300):
    """Download (or reuse the cached) bulk abundance CSV for all PRIME samples."""
    path = Path(cache_dir) / f"{db}_{rank}_{type_}.csv"
    if path.exists():
        print(f"[prime] using cached abundance table {path}")
        return pd.read_csv(path)

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/abundances/cache/{db}/{rank}/{type_}"
    print(f"[prime] downloading {url} ...")
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    path.write_bytes(r.content)
    print(f"[prime] saved {path} ({len(r.content) / 1e6:.1f} MB)")
    return pd.read_csv(path)


def fetch_sample_metadata(run_ids, cache_dir, base_url=BASE_URL_DEFAULT,
                          batch_size=1000, timeout=60):
    """Fetch BioProject/Body_Site/Phenotype/... for `run_ids`, batched via the
    POST /metadatas/sample endpoint (no bulk-metadata cache exists on the
    server), caching the combined result locally."""
    path = Path(cache_dir) / "sample_metadata.csv"
    run_ids = list(run_ids)
    if path.exists():
        # low_memory=False: PRIME metadata has ~85 sparse columns with mixed types
        cached = pd.read_csv(path, low_memory=False)
        if set(run_ids).issubset(set(cached["Run"])):
            print(f"[prime] using cached metadata {path} ({len(cached)} samples)")
            return cached[cached["Run"].isin(run_ids)].reset_index(drop=True)
        print(f"[prime] cache at {path} is missing some runs, refetching all {len(run_ids)} runs")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/metadatas/sample"
    n_batches = -(-len(run_ids) // batch_size)
    rows, not_found = [], []
    for i in range(0, len(run_ids), batch_size):
        batch = run_ids[i:i + batch_size]
        r = requests.post(url, json={"runs": batch}, timeout=timeout)
        r.raise_for_status()
        payload = r.json()
        rows.extend(payload.get("data", []))
        not_found.extend(payload.get("notFound", []))
        print(f"[prime] metadata batch {i // batch_size + 1}/{n_batches}: "
              f"{payload['summary']['found']}/{len(batch)} found")

    if not_found:
        print(f"[prime] WARNING: {len(not_found)} runs had no PRIME metadata "
              f"(dropped later at the merge): {not_found[:10]}{'...' if len(not_found) > 10 else ''}")

    meta = pd.DataFrame(rows)
    meta.to_csv(path, index=False)
    print(f"[prime] cached metadata for {len(meta)} samples to {path}")
    return meta


def load_prime(config):
    """Returns (X_df, meta_df) in the same shape as data._load_existing_phylum:
    X_df    -- samples x taxa, raw read counts (normalization applied later, in data.py)
    meta_df -- columns: sample_id, site_std, project (real PRIME BioProject/study_id)
    """
    prime_cfg = config.get("prime", {})
    cache_dir = prime_cfg.get("cache_dir", "./data/prime")
    base_url = prime_cfg.get("base_url", BASE_URL_DEFAULT)
    db = prime_cfg.get("db", "silva")
    rank = prime_cfg.get("rank", config.get("feature_level", "phylum"))
    abtype = prime_cfg.get("type", "absolute")
    batch_size = prime_cfg.get("metadata_batch_size", 1000)

    ab = fetch_abundance_table(cache_dir, db, rank, abtype, base_url)
    ab = ab.rename(columns={ab.columns[0]: "Run"})
    taxa = [c for c in ab.columns if c != "Run"]

    depth = ab[taxa].astype(float).sum(axis=1)
    keep = depth > 0
    dropped_empty = int((~keep).sum())
    ab = ab[keep].reset_index(drop=True)

    meta_raw = fetch_sample_metadata(ab["Run"].tolist(), cache_dir, base_url, batch_size)
    df = ab.merge(meta_raw[["Run", "BioProject", "Body_Site"]], on="Run", how="inner")
    n_no_meta = len(ab) - len(df)
    if n_no_meta:
        print(f"[prime] {n_no_meta} samples had no metadata match, dropped")

    X = df[taxa].astype(float).reset_index(drop=True)
    site_std, unmapped = harmonize_site_column(df["Body_Site"])
    if unmapped:
        top = sorted(unmapped.items(), key=lambda kv: -kv[1])[:10]
        print(f"[prime] {sum(unmapped.values())} samples had an unmapped Body_Site "
              f"(-> 'Other'); top unmapped terms: {top}")

    meta = pd.DataFrame({
        "sample_id": df["Run"].values,
        "site_std": site_std.values,
        "project": df["BioProject"].values,  # real PRIME study id -- no accession proxy
    })
    print(f"[prime] {len(meta)} samples ({dropped_empty} zero-depth dropped) | "
          f"{X.shape[1]} taxa | {meta.project.nunique()} real BioProject studies")
    return X, meta
