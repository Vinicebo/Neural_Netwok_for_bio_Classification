"""Entry point for the bootstrap self-training pipeline.

Usage: python main.py --config config.yaml

Runs S:6.2-6.4 (confidence_test mode) or additionally S:6.6 (self_training
mode, the "Simplified Testing" loop), per plano_bootstrap_selftraining.md.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import data
import evaluate
import model
import selftrain

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_pools(config: dict) -> data.Pools:
    features_df, labels_df = data.load(config)
    X, y_islabeled, groups, meta = data.merge_and_clean(features_df, labels_df, config)

    if config["feature_level"] == "genus" and (groups == "Unknown").all():
        # genus counts have no Body_Site of their own; join it in from phylum.
        phylum_config = {**config, "feature_level": "phylum"}
        phylum_features_df, phylum_labels_df = data.load(phylum_config)
        _, _, _, phylum_meta = data.merge_and_clean(phylum_features_df, phylum_labels_df, phylum_config)
        groups = data.attach_body_site(meta, phylum_meta)

    X = data.normalize(X, config.get("normalization", "relative"))
    return data.make_pools(X, y_islabeled, groups, config)


def run_confidence_test(pools: data.Pools, config: dict, output_dir: Path) -> dict:
    teacher = model.build_teacher(config)
    rng = np.random.default_rng(config.get("random_state", 42))

    supervised = None
    if isinstance(teacher, model.PUTeacher):
        neg_positions = teacher.sample_assumed_negatives(pools.unnamed_X, len(pools.named_train_X), rng)
        neg_mask = np.zeros(len(pools.unnamed_X), dtype=bool)
        neg_mask[neg_positions] = True
        teacher.fit(pools.named_train_X, pools.unnamed_X.loc[neg_mask].reset_index(drop=True))

        remaining_unnamed_X = pools.unnamed_X.loc[~neg_mask].reset_index(drop=True)
        n_test_neg = min(len(pools.named_test_X), len(remaining_unnamed_X))
        test_neg_positions = rng.choice(len(remaining_unnamed_X), size=n_test_neg, replace=False)
        test_X = pd.concat(
            [pools.named_test_X, remaining_unnamed_X.iloc[test_neg_positions]], axis=0, ignore_index=True
        )
        test_y = np.concatenate([np.ones(len(pools.named_test_X)), np.zeros(n_test_neg)])
        pos_col = int(np.where(teacher.classes_ == 1)[0][0])
        proba = teacher.predict_proba(test_X)
        supervised = evaluate.supervised_metrics(test_y, proba[:, pos_col])
        logger.info("Supervised holdout metrics (named vs assumed negatives): %s", supervised)
    else:
        teacher.fit(pools.named_train_X)

    report = evaluate.confidence_report(teacher, pools.named_test_X, pools.unnamed_X)
    evaluate.plot_confidence(report, str(output_dir / "confidence_histogram.png"))

    audit_named = evaluate.confidence_by_group(teacher, pools.named_test_X, pools.named_test_groups)
    audit_unnamed = evaluate.confidence_by_group(teacher, pools.unnamed_X, pools.unnamed_groups)
    audit_named.to_csv(output_dir / "confidence_by_bodysite_named.csv")
    audit_unnamed.to_csv(output_dir / "confidence_by_bodysite_unnamed.csv")
    logger.info("Confidence by Body_Site (named holdout):\n%s", audit_named)
    logger.info("Confidence by Body_Site (unnamed pool):\n%s", audit_unnamed)

    metrics = {
        "mode": "confidence_test",
        "teacher": config["teacher"],
        "named": report["named"],
        "unnamed": report["unnamed"],
        "separation_auroc": report["separation_auroc"],
    }
    if supervised is not None:
        metrics["supervised_holdout"] = supervised
    return metrics


def run_self_training_mode(pools: data.Pools, config: dict, output_dir: Path) -> dict:
    rng = np.random.default_rng(config.get("random_state", 42))
    result = selftrain.run_self_training(pools, config, rng)

    history_df = result["history"]
    history_df.to_csv(output_dir / "history.csv", index=False)

    teacher = result["teacher"]
    unnamed_eval_X = result["remaining_unlabeled_X"]
    if unnamed_eval_X.empty:
        logger.warning("Unlabeled reservoir fully consumed; falling back to the full unnamed pool for the final confidence report")
        unnamed_eval_X = pools.unnamed_X
    report = evaluate.confidence_report(teacher, pools.named_test_X, unnamed_eval_X)
    evaluate.plot_confidence(report, str(output_dir / "confidence_histogram_final.png"))

    if not history_df.empty:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history_df["iteration"], history_df["accuracy"], marker="o", label="test accuracy")
        ax.plot(history_df["iteration"], history_df["auroc"], marker="o", label="test AUROC")
        ax.set_xlabel("iteration")
        ax.set_ylabel("score")
        ax.set_ylim(0, 1)
        ax.set_title("Self-training progress")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "training_curve.png", dpi=150)
        plt.close(fig)
        logger.info("Saved training curve to %s", output_dir / "training_curve.png")

    metrics = {
        "mode": "self_training",
        "n_iterations": int(history_df["iteration"].max()) if not history_df.empty else 0,
        "final_test_metrics": (
            history_df.iloc[-1][["accuracy", "auroc", "aupr"]].to_dict() if not history_df.empty else {}
        ),
        "separation_auroc_final": report["separation_auroc"],
        "final_training_set_size": len(result["final_labeled_X"]),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Bootstrap self-training pipeline")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config = load_config(args.config)
    output_dir = Path(config.get("output_dir", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    pools = load_pools(config)

    if config["mode"] == "confidence_test":
        metrics = run_confidence_test(pools, config, output_dir)
    elif config["mode"] == "self_training":
        metrics = run_self_training_mode(pools, config, output_dir)
    else:
        raise ValueError(f"Unknown mode: {config['mode']}")

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Done. Metrics:\n%s", json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
