"""Teacher models.

- PUTeacher: RandomForestClassifier trained on named positives + assumed
  negatives sampled from the unlabeled pool ("pu_negatives", used by the
  Simplified Testing / self-training loop, S:6.6).
- OneClassTeacher: IsolationForest / OneClassSVM trained only on named
  positives ("one_class", Stage 1 confidence test, S:6.3).

Both expose a unified `confidence(X) -> ndarray in [0, 1]` interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM


class PUTeacher:
    """Positive class = 1 (named), assumed-negative class = 0 (sampled from
    the unlabeled pool)."""

    def __init__(self, config: dict):
        rf_params = dict(config.get("rf", {}))
        rf_params.setdefault("random_state", config.get("random_state", 42))
        self.model = RandomForestClassifier(**rf_params)
        self.n_assumed_negatives = config.get("n_assumed_negatives")

    def sample_assumed_negatives(self, unnamed_X: pd.DataFrame, n_positives: int, rng: np.random.Generator) -> np.ndarray:
        """Positional indices into `unnamed_X` to use as assumed negatives."""
        n = self.n_assumed_negatives or n_positives
        n = min(n, len(unnamed_X))
        return rng.choice(len(unnamed_X), size=n, replace=False)

    def fit(self, X_pos, X_neg):
        if isinstance(X_pos, pd.DataFrame):
            X = pd.concat([X_pos, X_neg], axis=0, ignore_index=True)
        else:
            X = np.concatenate([np.asarray(X_pos), np.asarray(X_neg)], axis=0)
        y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
        self.model.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def confidence(self, X) -> np.ndarray:
        """Max class probability per sample -- already in [0, 1]."""
        return self.predict_proba(X).max(axis=1)

    @property
    def classes_(self):
        return self.model.classes_


class OneClassTeacher:
    """Confidence = decision_function/score_samples, min-max normalized to
    [0, 1] against the range observed on the training (named) data."""

    def __init__(self, config: dict):
        oc_config = config.get("one_class", {})
        self.method = oc_config.get("method", "isolation_forest")
        contamination = oc_config.get("contamination", 0.1)
        random_state = config.get("random_state", 42)
        if self.method == "isolation_forest":
            self.model = IsolationForest(contamination=contamination, random_state=random_state)
        elif self.method == "one_class_svm":
            self.model = OneClassSVM(nu=contamination)
        else:
            raise ValueError(f"Unknown one_class method: {self.method}")
        self._score_min: float | None = None
        self._score_max: float | None = None

    def _raw_score(self, X) -> np.ndarray:
        if hasattr(self.model, "score_samples"):
            return self.model.score_samples(X)
        return self.model.decision_function(X)

    def fit(self, X_pos):
        self.model.fit(X_pos)
        fitted_scores = self._raw_score(X_pos)
        self._score_min = float(fitted_scores.min())
        self._score_max = float(fitted_scores.max())
        return self

    def confidence(self, X) -> np.ndarray:
        scores = self._raw_score(X)
        span = (self._score_max - self._score_min) or 1e-9
        normalized = (scores - self._score_min) / span
        return np.clip(normalized, 0.0, 1.0)


def build_teacher(config: dict):
    teacher_type = config.get("teacher", "one_class")
    if teacher_type == "pu_negatives":
        return PUTeacher(config)
    if teacher_type == "one_class":
        return OneClassTeacher(config)
    raise ValueError(f"Unknown teacher type: {teacher_type}")
