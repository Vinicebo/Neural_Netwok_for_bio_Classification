"""Ablation: does deleting biologically uninterpretable features help?

This is the SIMPLE BASELINE any sophisticated denoising method (autoencoder,
diffusion, a pretrained transformer) has to beat. If merely deleting the bad
features already closes the LOPO/baseline gap, a generative model is hard to
justify; if it does not, that is precisely the motivation argument. Both
outcomes are publishable, but they have to be measured before investing in
architecture.

Conditions (all with the same seed and the same config.yaml hyperparameters):
  A  baseline            -- every feature (sanity check: must reproduce today's numbers)
  B  -unassigned         -- drop taxa with no assignment past domain
  C  -(unassigned u spurious)
  D  -(spurious \\ unassigned)  -- spurious ONLY, so the two families are separable
     (note: `d__Bacteria;__` sits in both sets, so D must subtract, not just filter)

Each condition runs under two normalizations, because dropping columns changes the
row sums: (i) raw counts, as the pipeline does today, and (ii) relative abundance
RECOMPUTED after the removal. If the two disagree, that is itself a finding.

Validation logic is reused from validate.py -- nothing is reimplemented here.

Execution: a genus run takes ~3 h, and the first attempt died when the laptop slept
and then shut down -- losing everything, since results were only written at the end
and stdout was block-buffered. So each finished condition is appended to
`ablation_checkpoint.jsonl` (and the summary CSV rewritten), and re-running the same
command resumes: conditions already in the checkpoint are skipped when their
signature (normalization, column count, dropped set) matches. On Windows the process
also asks the OS not to idle-sleep while it runs.

Run from bodysite_xproject/:
    python experiments/ablation_unassigned.py --config config.yaml
"""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design, lopo, mixed_cv_baseline, project_control  # noqa: E402

SPURIOUS_RATIO_THRESHOLD = 5.0
CHECKPOINT_NAME = "ablation_checkpoint.jsonl"

# SetThreadExecutionState flags, from winbase.h
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def unassigned_columns(columns):
    """Taxa with no assignment past domain. Detected by pattern so this keeps
    working at order/genus level, where the names differ."""
    return [c for c in columns if c.endswith(";__") or c.startswith("Unassigned")]


def spurious_columns(path, columns, threshold=SPURIOUS_RATIO_THRESHOLD):
    """Read the study-vs-bodysite importance ratio table produced by
    experiments/study_feature_importance.py."""
    if not Path(path).exists():
        raise SystemExit(f"missing {path} -- run experiments/study_feature_importance.py first")
    df = pd.read_csv(path)
    hits = df.loc[df["importance_ratio"] >= threshold, "taxon"].tolist()
    return [c for c in hits if c in set(columns)]


def keep_awake(enable=True):
    """Ask Windows not to idle-sleep while this process runs (the request video
    players make). It lapses when the process exits and changes no power setting;
    closing the lid still sleeps the machine. Returns whether it took effect."""
    if sys.platform != "win32":
        return False
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.restype = ctypes.c_uint
    flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if enable else 0)
    set_state(flags)
    # The return value is the *previous* state, so a second identical call confirms
    # the first one is in force.
    return set_state(flags) == flags


def condition_signature(drop, normalization, n_columns):
    digest = hashlib.sha1("\n".join(sorted(drop)).encode("utf-8")).hexdigest()[:16]
    return f"{normalization}|{n_columns}|{digest}"


def load_checkpoint(path):
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            # a line cut off by a hard kill -- that condition simply runs again
            print(f"[ablation] skipping unreadable checkpoint line ({len(line)} chars)")
            continue
        done[rec["key"]] = rec  # a later record for the same key wins
    return done


def append_checkpoint(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def preview(cols, k=3):
    """At genus these sets hold hundreds of long taxonomy strings: the log gets a
    preview, the full lists go to ablation_results.json."""
    return f"{cols[:k]}" + (f" ... (+{len(cols) - k} more)" if len(cols) > k else "")


def run_condition(X, meta, config, name, drop, normalization):
    keep = [c for c in X.columns if c not in set(drop)]
    Xc = X[keep]
    if normalization == "relative":
        # Recompute AFTER removal -- this is the whole point of the second arm.
        Xc = Xc.div(Xc.sum(axis=1), axis=0).fillna(0.0)

    y, groups = meta.site_std.values, meta.project.values
    t0 = time.time()
    lo = lopo(Xc, y, groups, config)
    mixed = mixed_cv_baseline(Xc, y, config)
    ctrl = project_control(Xc, groups, config)
    elapsed = time.time() - t0

    row = {
        "condition": name,
        "normalization": normalization,
        "n_features": len(keep),
        "n_dropped": len(X.columns) - len(keep),
        "lopo_balacc": round(lo["pooled_balanced_accuracy"], 4),
        "lopo_macro_f1": round(lo["pooled_macro_f1"], 4),
        "mixed_baseline": round(mixed["balanced_accuracy"], 4),
        "gap": round(mixed["balanced_accuracy"] - lo["pooled_balanced_accuracy"], 4),
        "study_control_acc": round(ctrl.get("accuracy", float("nan")), 4),
        "n_held_out_projects": lo["n_held_out_projects"],
        "elapsed_seconds": round(elapsed, 1),
    }
    print(f"  [{name}/{normalization}] feats={row['n_features']} "
          f"LOPO={row['lopo_balacc']:.3f} mixed={row['mixed_baseline']:.3f} "
          f"gap={row['gap']:.3f} study_ctrl={row['study_control_acc']:.3f} ({elapsed:.0f}s)")
    return row, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_ablation")
    args = ap.parse_args()
    # Line-buffered even when redirected to a file, so progress reaches the log as it
    # happens.
    sys.stdout.reconfigure(line_buffering=True)

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    print(f"[ablation] {len(meta)} samples / {len(eligible)} body sites / "
          f"{X.shape[1]} features")

    unassigned = unassigned_columns(X.columns)
    spurious_path = Path(config["out_dir"]) / "spurious_taxa_candidates.csv"
    spurious = spurious_columns(spurious_path, X.columns)
    spurious_only = [c for c in spurious if c not in set(unassigned)]
    overlap = [c for c in spurious if c in set(unassigned)]

    total_counts = X.to_numpy().sum()
    frac = lambda cols: float(X[cols].to_numpy().sum() / total_counts) if cols else 0.0  # noqa: E731

    print(f"\n[ablation] UNASSIGNED ({len(unassigned)}): {preview(unassigned)}")
    print(f"           -> {frac(unassigned):.2%} of all counts")
    print(f"[ablation] SPURIOUS ratio>={SPURIOUS_RATIO_THRESHOLD} ({len(spurious)}): "
          f"{preview(spurious)}")
    print(f"           -> {frac(spurious):.2%} of all counts")
    print(f"[ablation] overlap between the two sets ({len(overlap)}): {preview(overlap)}")
    print(f"[ablation] SPURIOUS-only (used by condition D, {len(spurious_only)}): "
          f"{preview(spurious_only)}")

    conditions = {
        "A_baseline": [],
        "B_minus_unassigned": unassigned,
        "C_minus_unassigned_and_spurious": sorted(set(unassigned) | set(spurious)),
        "D_minus_spurious_only": spurious_only,
    }

    ckpt = out / CHECKPOINT_NAME
    done = load_checkpoint(ckpt)
    if done:
        print(f"\n[ablation] resuming: {len(done)} condition(s) already in {ckpt}")
    awake = keep_awake(True)
    print(f"[ablation] idle-sleep block: {'on' if awake else 'off (not Windows, or the call failed)'}")

    rows, detail = [], {}
    try:
        for norm in ["none", "relative"]:
            print(f"\n=== normalization: {norm} ===")
            for name, drop in conditions.items():
                key = f"{name}|{norm}"
                sig = condition_signature(drop, norm, X.shape[1])
                rec = done.get(key)
                if rec is not None and rec["signature"] == sig:
                    print(f"  [{name}/{norm}] from checkpoint: LOPO={rec['row']['lopo_balacc']:.3f}")
                else:
                    if rec is not None:
                        print(f"  [{name}/{norm}] checkpoint is for a different feature set -- re-running")
                    print(f"  [{name}/{norm}] started {time.strftime('%Y-%m-%d %H:%M:%S')}")
                    row, lo = run_condition(X, meta, config, name, drop, norm)
                    rec = {"key": key, "signature": sig, "row": row,
                           "detail": {"dropped": list(drop), "labels": lo["labels"],
                                      "confusion_matrix": lo["confusion_matrix"]}}
                    append_checkpoint(ckpt, rec)
                rows.append(rec["row"])
                detail[key] = rec["detail"]
                # rewritten after every condition, so an interruption keeps what finished
                pd.DataFrame(rows).to_csv(out / "ablation_summary.csv", index=False)
    finally:
        keep_awake(False)

    table = pd.DataFrame(rows)
    table.to_csv(out / "ablation_summary.csv", index=False)
    (out / "ablation_results.json").write_text(json.dumps(
        {"feature_sets": {"unassigned": unassigned, "spurious": spurious,
                          "spurious_only": spurious_only, "overlap": overlap},
         "count_fraction": {"unassigned": frac(unassigned), "spurious": frac(spurious)},
         "rows": rows, "detail": detail}, indent=2, ensure_ascii=False))

    # deltas vs the matching baseline within each normalization
    print("\n=== ABLATION SUMMARY (delta vs A_baseline, per normalization) ===")
    parts = []
    for norm, grp in table.groupby("normalization", sort=False):
        base = grp[grp.condition == "A_baseline"].iloc[0]
        g = grp.copy()
        for col in ["lopo_balacc", "mixed_baseline", "gap", "study_control_acc"]:
            g[f"d_{col}"] = (g[col] - base[col]).round(4)
        parts.append(g)
    final = pd.concat(parts)
    print(final[["condition", "normalization", "n_features", "lopo_balacc", "d_lopo_balacc",
                 "gap", "d_gap", "study_control_acc", "d_study_control_acc"]]
          .to_string(index=False))

    print("\nReading: what matters is not LOPO going up -- it is the GAP shrinking "
          "TOGETHER WITH the study control falling. If LOPO drops alongside the study "
          "control, we removed real biology too.")
    print(f"[save] {out / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()
