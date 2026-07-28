"""Confidence reporting, plots and supervised metrics.

The core question this answers (per the professor's request, S:6.4): does the
teacher's confidence separate named (labeled) samples from unnamed (unlabeled
pool) samples? If it doesn't, the teacher isn't ready for pseudo-labeling.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

logger = logging.getLogger(__name__)


def _describe(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else float("nan"),
        "median": float(np.median(values)) if values.size else float("nan"),
        "std": float(values.std()) if values.size else float("nan"),
        "min": float(values.min()) if values.size else float("nan"),
        "max": float(values.max()) if values.size else float("nan"),
    }


def confidence_report(teacher, named_test_X, unnamed_X) -> dict:
    """Confidence scores + summary stats for named-test vs. unnamed pools."""
    named_conf = np.asarray(teacher.confidence(named_test_X))
    unnamed_conf = np.asarray(teacher.confidence(unnamed_X))

    report = {
        "named": _describe(named_conf),
        "unnamed": _describe(unnamed_conf),
        "named_conf": named_conf,
        "unnamed_conf": unnamed_conf,
        "separation_auroc": _named_vs_unnamed_auroc(named_conf, unnamed_conf),
    }
    logger.info("Confidence (named):   %s", report["named"])
    logger.info("Confidence (unnamed): %s", report["unnamed"])
    logger.info("Separation AUROC ('is this sample named?'): %.4f", report["separation_auroc"])
    return report


def _named_vs_unnamed_auroc(named_conf: np.ndarray, unnamed_conf: np.ndarray) -> float:
    """AUROC of using confidence to distinguish named (1) from unnamed (0)."""
    if named_conf.size == 0 or unnamed_conf.size == 0:
        return float("nan")
    y = np.concatenate([np.ones_like(named_conf), np.zeros_like(unnamed_conf)])
    scores = np.concatenate([named_conf, unnamed_conf])
    return float(roc_auc_score(y, scores))


def confidence_by_group(teacher, X: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Mean/median confidence per Body_Site -- confounding audit (S:7.2):
    high confidence should not come only from the dominant site (Stool/feces)."""
    conf = np.asarray(teacher.confidence(X))
    df = pd.DataFrame({"Body_Site": groups.to_numpy(), "confidence": conf})
    summary = df.groupby("Body_Site")["confidence"].agg(["count", "mean", "median", "std"])
    return summary.sort_values("mean", ascending=False)


def plot_confidence(report: dict, output_path: str, thresholds: np.ndarray | None = None) -> None:
    """Overlaid histogram (named vs unnamed) + pass-rate-by-threshold curve. Saves a PNG."""
    thresholds = thresholds if thresholds is not None else np.linspace(0.0, 1.0, 101)
    named_conf = report["named_conf"]
    unnamed_conf = report["unnamed_conf"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    bins = np.linspace(0.0, 1.0, 41)
    ax.hist(unnamed_conf, bins=bins, alpha=0.55, label=f"unnamed (n={len(unnamed_conf)})", color="#d95f02", density=True)
    ax.hist(named_conf, bins=bins, alpha=0.55, label=f"named (n={len(named_conf)})", color="#1b9e77", density=True)
    ax.set_xlabel("teacher confidence")
    ax.set_ylabel("density")
    ax.set_title(f"Confidence distribution (AUROC={report['separation_auroc']:.3f})")
    ax.legend()

    ax = axes[1]
    named_pass = [np.mean(named_conf >= t) for t in thresholds]
    unnamed_pass = [np.mean(unnamed_conf >= t) for t in thresholds]
    ax.plot(thresholds, named_pass, label="named pass rate", color="#1b9e77")
    ax.plot(thresholds, unnamed_pass, label="unnamed pass rate", color="#d95f02")
    ax.set_xlabel("threshold")
    ax.set_ylabel("fraction >= threshold")
    ax.set_title("Pass rate by confidence threshold")
    ax.legend()

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confidence plot to %s", output_path)


def supervised_metrics(y_true, y_score, y_pred=None) -> dict:
    """AUROC/AUPR/accuracy for the pu_negatives holdout (named vs. assumed negatives)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    metrics = {}
    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
        metrics["aupr"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["auroc"] = float("nan")
        metrics["aupr"] = float("nan")
    if y_pred is None:
        y_pred = (y_score >= 0.5).astype(int)
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    return metrics
