"""Audit the crossed design and validate the body-site classifier honestly.

Key idea: the honest metric is Leave-One-Project-Out (LOPO). We train on all projects but
one and test on the held-out project, so a high score means the model recognizes body site
in data it has never seen -- not a project-specific fingerprint. We also report a mixed
Stratified k-fold baseline (should be higher) and a "predict the project" control (shows a
project signal exists), so the gap between them is interpretable.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (balanced_accuracy_score, f1_score, accuracy_score,
                             confusion_matrix)


def audit_design(meta, min_projects_per_site):
    """Return the project x site matrix and the list of eligible sites."""
    ct = pd.crosstab(meta.site_std, meta.project)
    n_proj_per_site = (ct > 0).sum(axis=1).sort_values(ascending=False)
    eligible = n_proj_per_site[n_proj_per_site >= min_projects_per_site].index.tolist()
    eligible = [s for s in eligible if s != "Other"]
    print("[audit] projects per site:\n" + n_proj_per_site.to_string())
    print(f"[audit] eligible sites (>= {min_projects_per_site} projects): {eligible}")
    return n_proj_per_site, eligible


def _rf(config):
    return RandomForestClassifier(**config["rf"])


def lopo(X, y, groups, config):
    """Leave-One-Project-Out. Only projects with >= min_test_samples are held out,
    but every fold still trains on all other samples. Returns pooled + per-project."""
    Xv, y, groups = X.values, np.asarray(y), np.asarray(groups)
    min_test = config.get("min_test_samples", 25)
    test_projects = [p for p in np.unique(groups) if (groups == p).sum() >= min_test]

    y_true_all, y_pred_all, per_project = [], [], []
    for p in test_projects:
        te = groups == p
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        clf = _rf(config).fit(Xv[tr], y[tr])
        pred = clf.predict(Xv[te])
        acc = accuracy_score(y[te], pred)
        per_project.append({"project": p, "n": int(te.sum()), "accuracy": float(acc)})
        y_true_all.append(y[te]); y_pred_all.append(pred)

    y_true_all = np.concatenate(y_true_all); y_pred_all = np.concatenate(y_pred_all)
    labels = sorted(np.unique(y).tolist())
    return {
        "n_held_out_projects": len(per_project),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(y_true_all, y_pred_all)),
        "pooled_macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro")),
        "mean_project_accuracy": float(np.mean([d["accuracy"] for d in per_project])),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true_all, y_pred_all, labels=labels).tolist(),
        "per_project": sorted(per_project, key=lambda d: d["accuracy"]),
    }


def mixed_cv_baseline(X, y, config, n_splits=5):
    """Stratified k-fold mixing projects (leaks project signal on purpose -> upper bound)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=config["random_state"])
    pred = cross_val_predict(_rf(config), X.values, np.asarray(y), cv=skf, n_jobs=None)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


def project_control(X, groups, config, n_splits=3, min_samples=40):
    """Predict the project id from features. High score => strong project fingerprint."""
    groups = np.asarray(groups)
    big = pd.Series(groups).value_counts()
    keep = big[big >= min_samples].index
    m = np.isin(groups, keep)
    if m.sum() < 100 or len(keep) < 2:
        return {"note": "not enough large projects for control"}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=config["random_state"])
    pred = cross_val_predict(_rf(config), X.values[m], groups[m], cv=skf, n_jobs=None)
    return {
        "n_projects": int(len(keep)),
        "accuracy": float(accuracy_score(groups[m], pred)),
        "chance": float(1.0 / len(keep)),
    }
