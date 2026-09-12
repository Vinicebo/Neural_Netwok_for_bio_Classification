"""How big is the taxon vocabulary at each rank, and how sparse is the matrix?

Motivation: a foundation-model direction (e.g. scDifformer, Guo et al. NAR 2026)
treats every taxon as a token. That paper's vocabulary is 23,698 genes. At phylum
level we have ~134 taxa -- likely far too few for a context model to have anything
to learn. This script measures the actual vocabulary and sparsity at phylum, order
and genus so that decision rests on numbers instead of intuition.

The ">= 1% prevalence" column is a CHARACTERIZATION metric, not a filter: nothing
here changes the pipeline.

Run from bodysite_xproject/:
    python experiments/vocab_size_by_rank.py --config config.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest_prime import BASE_URL_DEFAULT, fetch_abundance_table  # noqa: E402

RANKS = ["phylum", "order", "genus"]
SCDIFFORMER_VOCAB = 23698  # gene vocabulary of the reference foundation model


def api_vocab_size(rank, db="silva", base_url=BASE_URL_DEFAULT, timeout=120):
    """Vocabulary size straight from the API -- no need to download the matrix."""
    try:
        r = requests.get(f"{base_url}/taxa/{db}/list", params={"rank": rank}, timeout=timeout)
        r.raise_for_status()
        return len(r.json().get("data", []))
    except Exception as exc:  # noqa: BLE001 - diagnostic script, keep going
        print(f"[vocab] WARNING: could not read /taxa/{db}/list for {rank}: {exc}")
        return None


def rank_stats(rank, config):
    prime = config.get("prime", {})
    ab = fetch_abundance_table(
        prime.get("cache_dir", "./data/prime"), prime.get("db", "silva"),
        rank, prime.get("type", "absolute"), prime.get("base_url", BASE_URL_DEFAULT))
    ab = ab.rename(columns={ab.columns[0]: "Run"})
    taxa = [c for c in ab.columns if c != "Run"]
    X = ab[taxa].astype(float)

    # drop zero-depth samples, exactly as the pipeline does
    depth = X.sum(axis=1)
    X = X[depth > 0].reset_index(drop=True)

    nonzero = X > 0
    prevalence = nonzero.mean(axis=0)
    per_sample_nonzero = nonzero.sum(axis=1)
    q = prevalence.quantile([0.25, 0.5, 0.75])

    return {
        "rank": rank,
        "n_taxa_matrix": len(taxa),
        "n_taxa_api": api_vocab_size(rank, prime.get("db", "silva"),
                                     prime.get("base_url", BASE_URL_DEFAULT)),
        "n_samples": int(len(X)),
        "n_taxa_prevalence_ge_1pct": int((prevalence >= 0.01).sum()),
        "n_taxa_prevalence_ge_10pct": int((prevalence >= 0.10).sum()),
        "sparsity_pct_zeros": round(float((~nonzero).to_numpy().mean() * 100), 2),
        "median_nonzero_taxa_per_sample": float(per_sample_nonzero.median()),
        "mean_nonzero_taxa_per_sample": round(float(per_sample_nonzero.mean()), 1),
        "prevalence_q25": round(float(q.loc[0.25]), 4),
        "prevalence_median": round(float(q.loc[0.50]), 4),
        "prevalence_q75": round(float(q.loc[0.75]), 4),
        "vs_scdifformer_vocab_ratio": round(len(taxa) / SCDIFFORMER_VOCAB, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ranks", nargs="*", default=RANKS)
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    print("[vocab] vocabulary size straight from the API (before any download):")
    for r in args.ranks:
        print(f"  {r:8s} {api_vocab_size(r, config.get('prime', {}).get('db', 'silva'))}")

    rows = []
    for rank in args.ranks:
        print(f"\n[vocab] === {rank} ===")
        rows.append(rank_stats(rank, config))
        print(f"  {rows[-1]}")

    df = pd.DataFrame(rows)
    # Merge with any previously computed ranks -- running with --ranks genus must
    # not wipe the phylum/order rows.
    path = out / "vocab_size_by_rank.csv"
    if path.exists():
        df = (pd.concat([pd.read_csv(path), df])
              .drop_duplicates(subset=["rank"], keep="last"))
    rank_order = {"phylum": 0, "class": 1, "order": 2, "family": 3, "genus": 4, "species": 5}
    df = (df.assign(_o=df["rank"].map(rank_order).fillna(99))
          .sort_values("_o").drop(columns="_o"))
    df.to_csv(path, index=False)
    print(f"\n[save] {path}")

    print("\n=== VOCABULARY BY RANK ===")
    print(df[["rank", "n_taxa_matrix", "n_taxa_prevalence_ge_1pct", "sparsity_pct_zeros",
              "median_nonzero_taxa_per_sample", "vs_scdifformer_vocab_ratio"]]
          .to_string(index=False))
    print(f"\nReference: scDifformer's token vocabulary is {SCDIFFORMER_VOCAB:,} genes.")
    for _, r in df.iterrows():
        print(f"  {r['rank']:8s} {r['n_taxa_matrix']:>6,} taxa = "
              f"{r['n_taxa_matrix'] / SCDIFFORMER_VOCAB:.1%} of that vocabulary "
              f"({SCDIFFORMER_VOCAB / r['n_taxa_matrix']:.0f}x smaller)")


if __name__ == "__main__":
    main()
