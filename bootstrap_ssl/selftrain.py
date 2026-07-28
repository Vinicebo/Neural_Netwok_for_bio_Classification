"""Self-training (pseudo-labeling) loop -- the "Simplified Testing" pipeline:

  Training Data (named + pseudo-labeled) --> Teacher Training --> Teacher RF
  Classifier --(Test Data)--> plot test accuracy
                    ^                    |
                    |             Class Probabilities
       Assign Pseudo-labels             |
         (argmax)  <----  max prob >= threshold?  <----  1st weakly augmented
              |                                          unlabeled batch
              +--------------- merge into Training Data <-- Random sampling
                                                             of Unlabeled Data

Only runs when config.mode == "self_training" (plano_bootstrap_selftraining.md S:6.6).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from augment import weak_augment
from data import Pools
from evaluate import supervised_metrics
from model import PUTeacher, build_teacher

logger = logging.getLogger(__name__)


def _init_labeled_set(pools: Pools, teacher: PUTeacher, rng: np.random.Generator):
    """Seed training set: all named-train positives + one fixed draw of
    assumed negatives from the unlabeled pool. Returns (X, y, remaining_unlabeled_X)."""
    neg_positions = teacher.sample_assumed_negatives(pools.unnamed_X, len(pools.named_train_X), rng)
    neg_mask = np.zeros(len(pools.unnamed_X), dtype=bool)
    neg_mask[neg_positions] = True

    assumed_neg_X = pools.unnamed_X.loc[neg_mask].reset_index(drop=True)
    remaining_X = pools.unnamed_X.loc[~neg_mask].reset_index(drop=True)

    labeled_X = pd.concat([pools.named_train_X, assumed_neg_X], axis=0, ignore_index=True)
    labeled_y = np.concatenate([np.ones(len(pools.named_train_X)), np.zeros(len(assumed_neg_X))])
    return labeled_X, labeled_y, remaining_X


def _build_fixed_test_set(pools: Pools, remaining_X: pd.DataFrame, rng: np.random.Generator, n_neg: int | None = None):
    """Fixed labeled test set used to track accuracy every iteration:
    named_test (positives) + a held-out draw of assumed negatives, removed
    from the reservoir so the loop never trains on them."""
    n_neg = n_neg or len(pools.named_test_X)
    n_neg = min(n_neg, len(remaining_X))
    neg_positions = rng.choice(len(remaining_X), size=n_neg, replace=False)
    neg_mask = np.zeros(len(remaining_X), dtype=bool)
    neg_mask[neg_positions] = True

    test_neg_X = remaining_X.loc[neg_mask].reset_index(drop=True)
    remaining_X = remaining_X.loc[~neg_mask].reset_index(drop=True)

    test_X = pd.concat([pools.named_test_X, test_neg_X], axis=0, ignore_index=True)
    test_y = np.concatenate([np.ones(len(pools.named_test_X)), np.zeros(len(test_neg_X))])
    return test_X, test_y, remaining_X


def run_self_training(pools: Pools, config: dict, rng: np.random.Generator | None = None) -> dict:
    """Runs the Simplified Testing loop and returns the final teacher, the
    accumulated training set and the per-iteration history."""
    rng = rng if rng is not None else np.random.default_rng(config.get("random_state", 42))

    teacher = build_teacher({**config, "teacher": "pu_negatives"})
    if not isinstance(teacher, PUTeacher):
        raise ValueError("self_training mode requires teacher: pu_negatives")

    labeled_X, labeled_y, remaining_X = _init_labeled_set(pools, teacher, rng)
    test_X, test_y, remaining_X = _build_fixed_test_set(pools, remaining_X, rng)

    threshold = config.get("threshold", 0.8)
    max_iterations = config.get("max_iterations", 10)
    samples_per_iteration = config.get("samples_per_iteration", 2000)
    aug_method = config.get("augmentation", "multinomial")
    aug_strength = config.get("aug_strength", 0.1)

    history = []
    n_confident_prev = None

    for iteration in range(1, max_iterations + 1):
        pos_mask = labeled_y == 1
        teacher.fit(
            labeled_X.loc[pos_mask].reset_index(drop=True),
            labeled_X.loc[~pos_mask].reset_index(drop=True),
        )

        pos_col = int(np.where(teacher.classes_ == 1)[0][0])
        test_proba = teacher.predict_proba(test_X)
        test_pred = teacher.classes_[np.argmax(test_proba, axis=1)]
        test_metrics = supervised_metrics(test_y, test_proba[:, pos_col], y_pred=test_pred)

        if len(remaining_X) == 0:
            logger.info("Iteration %d: unlabeled reservoir exhausted, stopping", iteration)
            history.append(
                {
                    "iteration": iteration,
                    "n_sampled": 0,
                    "n_confident": 0,
                    "n_pos_pseudo": 0,
                    "n_neg_pseudo": 0,
                    "reservoir_remaining": 0,
                    **test_metrics,
                }
            )
            break

        batch_size = min(samples_per_iteration, len(remaining_X))
        batch_positions = rng.choice(len(remaining_X), size=batch_size, replace=False)
        batch_mask = np.zeros(len(remaining_X), dtype=bool)
        batch_mask[batch_positions] = True
        batch_X = remaining_X.loc[batch_mask].reset_index(drop=True)

        augmented_batch = weak_augment(batch_X, method=aug_method, strength=aug_strength, rng=rng)
        proba = teacher.predict_proba(augmented_batch)
        max_prob = proba.max(axis=1)
        confident = max_prob >= threshold
        n_confident = int(confident.sum())
        pseudo_labels = teacher.classes_[np.argmax(proba, axis=1)]

        if n_confident > 0:
            new_X = augmented_batch.loc[confident].reset_index(drop=True)
            new_y = pseudo_labels[confident]
            labeled_X = pd.concat([labeled_X, new_X], axis=0, ignore_index=True)
            labeled_y = np.concatenate([labeled_y, new_y])

        # Drop the sampled batch from the reservoir either way, so the loop
        # keeps making progress toward exhausting the unlabeled pool.
        remaining_X = remaining_X.loc[~batch_mask].reset_index(drop=True)

        n_pos_pseudo = int((pseudo_labels[confident] == 1).sum()) if n_confident else 0
        n_neg_pseudo = n_confident - n_pos_pseudo

        record = {
            "iteration": iteration,
            "n_sampled": batch_size,
            "n_confident": n_confident,
            "n_pos_pseudo": n_pos_pseudo,
            "n_neg_pseudo": n_neg_pseudo,
            "reservoir_remaining": len(remaining_X),
            **test_metrics,
        }
        history.append(record)
        logger.info(
            "Iteration %d: sampled=%d confident=%d (+%d/-%d) reservoir_left=%d test_acc=%.4f test_auroc=%.4f",
            iteration,
            batch_size,
            n_confident,
            n_pos_pseudo,
            n_neg_pseudo,
            len(remaining_X),
            test_metrics["accuracy"],
            test_metrics["auroc"],
        )

        if n_confident == 0 and n_confident_prev == 0:
            logger.info("Iteration %d: no confident samples two iterations in a row, stopping early", iteration)
            break
        n_confident_prev = n_confident

    return {
        "teacher": teacher,
        "history": pd.DataFrame(history),
        "final_labeled_X": labeled_X,
        "final_labeled_y": labeled_y,
        "test_X": test_X,
        "test_y": test_y,
        "remaining_unlabeled_X": remaining_X,
    }
