"""Decide, from the data, how finely the airway should be split.

Task 2 left one call open: "Throat -- se ficar muito proximo de Oral, avaliar
fundir com Oral ou manter separado, decidindo pelos dados."

The 7-class run answered part of it: 82% of Throat samples are predicted Oral
and 48% of Nasal are predicted Skin. This script measures the merge variants
head-to-head instead of inferring them from a confusion matrix.

Schemes compared (labels only; `validate.lopo` is reused untouched):
  S7_split        Nasal | Throat | LowerAirway   (current harmonize.py)
  S6_throat_oral  Throat -> Oral                 (nose still separate)
  S5_merged_back  Throat -> Oral, Nasal -> Skin, LowerAirway -> Oral
                  (i.e. let the biology dictate the classes)

Balanced accuracy is not comparable across schemes with different class counts,
so the table also reports the ratio to chance (1/n_classes).

Run from bodysite_xproject/:
    python experiments/site_scheme_test.py --config config.yaml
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
from validate import audit_design, lopo  # noqa: E402

SCHEMES = {
    "S7_split": {},
    "S6_throat_oral": {"Throat": "Oral"},
    "S5_merged_back": {"Throat": "Oral", "Nasal": "Skin", "LowerAirway": "Oral"},
}


def per_class_f1(cm, labels):
    out = {}
    cm = np.asarray(cm)
    for i, l in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        rec = tp / (tp + fn) if tp + fn else 0.0
        pre = tp / (tp + fp) if tp + fp else 0.0
        out[l] = round(2 * pre * rec / (pre + rec), 4) if pre + rec else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_site_scheme")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_all, meta_all = load_dataset(config)

    rows, detail = [], {}
    for name, merge_map in SCHEMES.items():
        meta = meta_all.copy()
        if merge_map:
            meta["site_std"] = meta["site_std"].replace(merge_map)

        _, eligible = audit_design(meta, config["min_projects_per_site"])
        mask = meta.site_std.isin(eligible).values
        X, m = X_all[mask].reset_index(drop=True), meta[mask].reset_index(drop=True)

        print(f"\n[scheme] {name}: {len(m)} samples, {len(eligible)} classes -> {eligible}")
        t0 = time.time()
        res = lopo(X, m.site_std.values, m.project.values, config)
        elapsed = time.time() - t0

        chance = 1.0 / len(res["labels"])
        f1s = per_class_f1(res["confusion_matrix"], res["labels"])
        rows.append({
            "scheme": name,
            "n_classes": len(res["labels"]),
            "n_samples": int(len(m)),
            "chance": round(chance, 4),
            "lopo_balanced_accuracy": round(res["pooled_balanced_accuracy"], 4),
            "ratio_to_chance": round(res["pooled_balanced_accuracy"] / chance, 3),
            "lopo_macro_f1": round(res["pooled_macro_f1"], 4),
            "worst_class": min(f1s, key=f1s.get),
            "worst_class_f1": min(f1s.values()),
            "elapsed_seconds": round(elapsed, 1),
        })
        detail[name] = {"labels": res["labels"], "per_class_f1": f1s,
                        "confusion_matrix": res["confusion_matrix"]}
        print(f"  balacc={res['pooled_balanced_accuracy']:.3f} "
              f"({res['pooled_balanced_accuracy'] / chance:.2f}x chance)  "
              f"macroF1={res['pooled_macro_f1']:.3f}  per-class F1={f1s}")

    table = pd.DataFrame(rows)
    table.to_csv(out / "site_scheme_comparison.csv", index=False)
    (out / "site_scheme_detail.json").write_text(
        json.dumps(detail, indent=2, ensure_ascii=False))

    print("\n=== SCHEME COMPARISON ===")
    print(table.to_string(index=False))
    best = table.loc[table["ratio_to_chance"].idxmax(), "scheme"]
    print(f"\n[BEST by ratio-to-chance] {best}")
    print(f"[save] {out / 'site_scheme_comparison.csv'}")


if __name__ == "__main__":
    main()
