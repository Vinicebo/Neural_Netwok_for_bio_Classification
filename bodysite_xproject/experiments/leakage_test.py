"""Test the leakage hypothesis: did the old accession-prefix proxy inflate LOPO?

Background: on the pre-PRIME source we had no real study id, so `project` was
`harmonize.project_id` (accession prefix + numeric bucket). Moving to PRIME's real
BioProject made the LOPO/baseline gap *grow* (0.152 -> 0.193). The proposed
explanation was that the proxy fragments one real study into several pseudo-projects,
so holding out a pseudo-project leaves sibling samples from the SAME study in the
training set -- leakage that flatters LOPO.

This script tests that directly: same PRIME data, same body-site labels, same
`validate.lopo` function, **only the `groups` vector changes**.

  arm A: groups = real BioProject          (the honest grouping)
  arm B: groups = harmonize.project_id(run) (the old proxy, applied to PRIME runs)

If arm B scores meaningfully higher than arm A, the leakage hypothesis is confirmed.
Also quantifies fragmentation: how many distinct proxy groups fall inside one
BioProject.

Run from bodysite_xproject/:
    python experiments/leakage_test.py --config config.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from harmonize import project_id  # noqa: E402
from validate import audit_design, lopo  # noqa: E402


def fragmentation_stats(sample_ids, real_projects):
    """How badly does the proxy shatter real studies (and vice versa)?"""
    df = pd.DataFrame({
        "sample_id": sample_ids,
        "real": real_projects,
        "proxy": [project_id(s) for s in sample_ids],
    })
    proxies_per_real = df.groupby("real")["proxy"].nunique()
    reals_per_proxy = df.groupby("proxy")["real"].nunique()

    stats = {
        "n_real_studies": int(df["real"].nunique()),
        "n_proxy_groups": int(df["proxy"].nunique()),
        "proxies_per_real_study_mean": float(proxies_per_real.mean()),
        "proxies_per_real_study_max": int(proxies_per_real.max()),
        "n_real_studies_split_into_multiple_proxies": int((proxies_per_real > 1).sum()),
        "pct_real_studies_fragmented": float((proxies_per_real > 1).mean() * 100),
        "reals_per_proxy_group_mean": float(reals_per_proxy.mean()),
        "reals_per_proxy_group_max": int(reals_per_proxy.max()),
        "n_proxy_groups_spanning_multiple_studies": int((reals_per_proxy > 1).sum()),
    }
    return stats, proxies_per_real.sort_values(ascending=False), df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_leakage_test")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if config.get("source") != "prime":
        raise SystemExit("This experiment expects source: prime in the config.")

    X, meta = load_dataset(config)

    # identical eligibility filtering to main.py, so y is the same in both arms
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    mask = meta.site_std.isin(eligible).values
    X, meta = X[mask].reset_index(drop=True), meta[mask].reset_index(drop=True)
    y = meta.site_std.values
    print(f"[leakage] {len(y)} samples across {len(eligible)} body sites")

    frag, proxies_per_real, mapping = fragmentation_stats(meta.sample_id.values,
                                                          meta.project.values)
    print("\n=== fragmentation of real studies by the accession proxy ===")
    for k, v in frag.items():
        print(f"  {k}: {v}")
    proxies_per_real.rename("n_proxy_groups").to_csv(out / "fragmentation_per_study.csv")

    groupings = {
        "A_real_bioproject": meta.project.values,
        "B_accession_proxy": mapping["proxy"].values,
    }

    rows = []
    for name, groups in groupings.items():
        print(f"\n[leakage] running LOPO grouped by {name} ...")
        t0 = time.time()
        res = lopo(X, y, groups, config)
        elapsed = time.time() - t0
        rows.append({
            "grouping": name,
            "n_groups_total": int(pd.Series(groups).nunique()),
            "n_held_out_groups": res["n_held_out_projects"],
            "pooled_balanced_accuracy": res["pooled_balanced_accuracy"],
            "pooled_macro_f1": res["pooled_macro_f1"],
            "mean_group_accuracy": res["mean_project_accuracy"],
            "elapsed_seconds": round(elapsed, 1),
        })
        print(f"  balanced_acc={res['pooled_balanced_accuracy']:.3f} "
              f"macro_f1={res['pooled_macro_f1']:.3f} "
              f"({res['n_held_out_projects']} folds, {elapsed:.0f}s)")

    table = pd.DataFrame(rows)
    table.to_csv(out / "lopo_grouping_comparison.csv", index=False)

    delta = (table.loc[table.grouping == "B_accession_proxy", "pooled_balanced_accuracy"].iloc[0]
             - table.loc[table.grouping == "A_real_bioproject", "pooled_balanced_accuracy"].iloc[0])
    if delta > 0.02:
        verdict = (f"CONFIRMED: the accession proxy scores {delta:+.3f} balanced accuracy "
                   f"higher than the real BioProject grouping on identical data. Since "
                   f"{frag['pct_real_studies_fragmented']:.0f}% of real studies are split "
                   f"across multiple proxy groups (max {frag['proxies_per_real_study_max']}), "
                   f"the old LOPO was inflated by same-study siblings left in training.")
    elif delta < -0.02:
        verdict = (f"REFUTED (opposite direction): the proxy scores {delta:+.3f} LOWER than "
                   f"real BioProject grouping. The gap growth needs another explanation.")
    else:
        verdict = (f"NOT CONFIRMED: the two groupings differ by only {delta:+.3f} balanced "
                   f"accuracy. Fragmentation alone does not explain the gap growth.")

    print("\n=== COMPARISON ===")
    print(table.to_string(index=False))
    print(f"\n[VERDICT] {verdict}")

    (out / "leakage_test.json").write_text(json.dumps(
        {"fragmentation": frag,
         "lopo_by_grouping": rows,
         "delta_balanced_accuracy_proxy_minus_real": delta,
         "verdict": verdict},
        indent=2, ensure_ascii=False))
    print(f"[save] {out / 'leakage_test.json'}")


if __name__ == "__main__":
    main()
