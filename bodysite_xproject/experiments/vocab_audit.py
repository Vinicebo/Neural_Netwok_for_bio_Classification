"""Audit the PRIME body-site vocabulary and the contents of the 'Other' bucket.

Produces two artifacts under outputs/:
  - prime_bodysite_vocab.csv  -- every distinct PRIME Body_Site with its sample
    count, study count, PRIME "system", and the category our rules map it to.
    This is the ground truth for redesigning harmonize._SITE_RULES.
  - other_bucket_audit.csv    -- just the rows that currently fall through to
    'Other', ordered by count (feeds the question to the professor about
    filtering non-human samples).

Run from the bodysite_xproject/ directory:
    python experiments/vocab_audit.py --config config.yaml
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harmonize import harmonize_site  # noqa: E402
from ingest_prime import BASE_URL_DEFAULT, fetch_sample_metadata  # noqa: E402


def fetch_bodysite_systems(base_url=BASE_URL_DEFAULT, timeout=60):
    """GET /bodysites/list -> {bodySiteName: system}. PRIME groups its 93 body
    sites into 10 high-level human systems, which is a useful sanity check on
    our own controlled vocabulary."""
    r = requests.get(f"{base_url}/bodysites/list", timeout=timeout)
    r.raise_for_status()
    data = r.json().get("data", [])
    return {d["bodySiteName"]: d["system"] for d in data}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))

    out = Path(config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = config.get("prime", {}).get("cache_dir", "./data/prime")
    base_url = config.get("prime", {}).get("base_url", BASE_URL_DEFAULT)

    meta_path = Path(cache_dir) / "sample_metadata.csv"
    if not meta_path.exists():
        raise SystemExit(f"No cached metadata at {meta_path}. Run main.py once first.")
    meta = pd.read_csv(meta_path, low_memory=False)
    print(f"[vocab] {len(meta)} cached PRIME samples")

    systems = fetch_bodysite_systems(base_url)
    print(f"[vocab] PRIME declares {len(systems)} body sites across "
          f"{len(set(systems.values()))} systems")

    grouped = meta.groupby("Body_Site").agg(
        n_samples=("Run", "count"),
        n_studies=("BioProject", "nunique"),
    ).reset_index()
    grouped["prime_system"] = grouped["Body_Site"].map(systems).fillna("(not in /bodysites/list)")
    grouped["mapped_to"] = grouped["Body_Site"].map(harmonize_site)
    grouped = grouped.sort_values("n_samples", ascending=False)

    vocab_path = out / "prime_bodysite_vocab.csv"
    grouped.to_csv(vocab_path, index=False)
    print(f"[vocab] {len(grouped)} distinct Body_Site values -> {vocab_path}")

    other = grouped[grouped["mapped_to"] == "Other"].copy()
    other_path = out / "other_bucket_audit.csv"
    other.to_csv(other_path, index=False)
    print(f"[vocab] {len(other)} terms ({other.n_samples.sum()} samples) fall to "
          f"'Other' -> {other_path}")

    print("\n=== current mapping totals ===")
    print(grouped.groupby("mapped_to")[["n_samples"]].sum()
          .join(grouped.groupby("mapped_to").size().rename("n_terms"))
          .sort_values("n_samples", ascending=False).to_string())

    print("\n=== PRIME system x our category (samples) ===")
    print(pd.pivot_table(grouped, index="prime_system", columns="mapped_to",
                         values="n_samples", aggfunc="sum", fill_value=0).to_string())


if __name__ == "__main__":
    main()
