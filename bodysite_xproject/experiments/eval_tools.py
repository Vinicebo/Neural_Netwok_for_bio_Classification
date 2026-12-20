"""Evaluation helpers that keep per-sample predictions (phase 0 of audit_and_methods.md).

validate.py is not changed. `lopo_predictions` repeats validate.lopo step by step (same held-out
projects, same order, same forest) and also returns every prediction, so precision, recall,
micro/macro F1, per-study scores and bootstrap intervals come from the saved file without a rerun.

`proxy_predictions` is the fast screening proxy: 10 folds by study (StratifiedGroupKFold, one fixed
assignment for every condition and seed), scored on the same samples as LOPO (projects with
>= min_test_samples). It is only for screening; anything kept is confirmed with LOPO.

Metrics from a predictions table (columns sample_id, project, site_true, site_pred):
    balacc6        balanced accuracy over every class (= validate's pooled LOPO number)
    balacc4        mean recall of Gut, Oral, Skin, Urogenital (predictions unchanged)
    macro_f1, micro_f1 (= accuracy with one label per sample), per-class precision/recall/F1
Uncertainty over studies: bootstrap of held-out studies, and a paired bootstrap / Wilcoxon for
differences between two arms on the same studies.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold

from validate import _rf

ROBUST = ["Gut", "Oral", "Skin", "Urogenital"]
PROXY_FOLDS, PROXY_SEED = 10, 0


# ----------------------------------------------------------------------------- predictions
def lopo_predictions(X, meta, config):
    """validate.lopo, keeping the predictions. Returns (summary, predictions)."""
    Xv = X.values if hasattr(X, "values") else X
    y, groups = meta.site_std.values, meta.project.values
    min_test = config.get("min_test_samples", 25)
    test_projects = [p for p in np.unique(groups) if (groups == p).sum() >= min_test]
    parts, per_project = [], []
    for p in test_projects:
        te = groups == p
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        pred = _rf(config).fit(Xv[tr], y[tr]).predict(Xv[te])
        per_project.append({"project": p, "n": int(te.sum()),
                            "accuracy": float(accuracy_score(y[te], pred))})
        parts.append(pd.DataFrame({"sample_id": meta.sample_id.values[te], "project": p,
                                   "site_true": y[te], "site_pred": pred}))
    pred = pd.concat(parts, ignore_index=True)
    summary = {"n_held_out_projects": len(per_project),
               "pooled_balanced_accuracy": float(balanced_accuracy_score(pred.site_true,
                                                                         pred.site_pred)),
               "pooled_macro_f1": float(f1_score(pred.site_true, pred.site_pred,
                                                 average="macro"))}
    return summary, pred


def proxy_folds(meta, config):
    """Fixed fold of every project: StratifiedGroupKFold on the scored design, seed PROXY_SEED.
    Computed once from the unfiltered table and reused, so filtering never moves projects."""
    sgkf = StratifiedGroupKFold(n_splits=PROXY_FOLDS, shuffle=True, random_state=PROXY_SEED)
    fold = {}
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(meta)), meta.site_std.values,
                                           meta.project.values)):
        for p in np.unique(meta.project.values[te]):
            fold[p] = k
    return fold


def proxy_predictions(X, meta, config, fold):
    """Train on 9 folds of studies, predict the 10th; score only projects LOPO would hold out."""
    Xv = X.values if hasattr(X, "values") else X
    y, groups = meta.site_std.values, meta.project.values
    f = pd.Series(groups).map(fold).values
    n = pd.Series(groups).value_counts()
    scored = pd.Series(groups).map(n).values >= config.get("min_test_samples", 25)
    parts = []
    for k in range(PROXY_FOLDS):
        te = (f == k) & scored
        tr = f != k
        if not te.any():
            continue
        pred = _rf(config).fit(Xv[tr], y[tr]).predict(Xv[te])
        parts.append(pd.DataFrame({"sample_id": meta.sample_id.values[te],
                                   "project": groups[te], "site_true": y[te],
                                   "site_pred": pred}))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- metrics
def metrics(pred, labels=None):
    """One row of metrics from a predictions table."""
    t, p = pred.site_true.values, pred.site_pred.values
    labels = labels or sorted(np.unique(t))
    prec, rec, f1, sup = precision_recall_fscore_support(t, p, labels=labels, zero_division=0)
    row = {"balacc6": balanced_accuracy_score(t, p),
           "balacc4": float(np.mean([rec[labels.index(c)] for c in ROBUST if c in labels])),
           "macro_f1": f1_score(t, p, average="macro", labels=labels, zero_division=0),
           "micro_f1": accuracy_score(t, p), "n_scored": len(t),
           "n_projects": pred.project.nunique()}
    for c, a, b, d in zip(labels, prec, rec, f1):
        row.update({f"precision_{c}": a, f"recall_{c}": b, f"f1_{c}": d})
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in row.items()}


def _study_confusions(pred, labels):
    """Confusion counts per held-out study: array (n_studies, n_labels, n_labels)."""
    ix = {c: i for i, c in enumerate(labels)}
    studies = sorted(pred.project.unique())
    s_ix = {s: i for i, s in enumerate(studies)}
    cm = np.zeros((len(studies), len(labels), len(labels)))
    np.add.at(cm, (pred.project.map(s_ix).values, pred.site_true.map(ix).values,
                   pred.site_pred.map(ix).values), 1)
    return studies, cm


def _balacc(cm, labels, subset=None):
    """Balanced accuracy from confusion counts (last two axes); classes without samples skipped."""
    rows = cm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.diagonal(cm, axis1=-2, axis2=-1) / rows
    if subset is not None:
        rec = rec[..., [labels.index(c) for c in subset if c in labels]]
    return np.nanmean(rec, axis=-1)


def bootstrap(preds, n_boot=2000, seed=0):
    """CI over held-out studies. `preds`: list of predictions tables (one per seed) of one arm.
    Each resample draws studies with replacement and averages the metric over seeds."""
    labels = sorted(np.unique(np.concatenate([p.site_true.unique() for p in preds])))
    cms = [_study_confusions(p, labels) for p in preds]
    studies = cms[0][0]
    stack = np.stack([c for _, c in cms])                     # seeds x studies x L x L
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=n_boot)
    tot = np.einsum("bs,ksij->bkij", w, stack)
    out = {}
    for name, sub in [("balacc6", None), ("balacc4", ROBUST)]:
        b = _balacc(tot, labels, sub).mean(axis=1)
        point = _balacc(stack.sum(1), labels, sub).mean()
        out[name] = {"mean": round(float(point), 4), "ci_low": round(float(np.percentile(b, 2.5)), 4),
                     "ci_high": round(float(np.percentile(b, 97.5)), 4)}
    return out


def paired(preds_a, preds_b, n_boot=2000, seed=0):
    """Arm a minus arm b on the same held-out studies, seeds paired in order.
    Paired bootstrap over studies (same resample for both arms) and a Wilcoxon signed-rank test on
    per-study scores (mean recall over the study's classes, averaged over seeds)."""
    labels = sorted(set(np.concatenate([p.site_true.unique() for p in preds_a + preds_b])))
    ca = [_study_confusions(p, labels) for p in preds_a]
    cb = [_study_confusions(p, labels) for p in preds_b]
    studies = sorted(set(ca[0][0]) & set(cb[0][0]))

    def align(c):
        s, m = c
        pos = {x: i for i, x in enumerate(s)}
        return m[[pos[x] for x in studies]]
    A = np.stack([align(c) for c in ca])
    B = np.stack([align(c) for c in cb])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(studies), np.full(len(studies), 1 / len(studies)), size=n_boot)
    out = {"n_studies": len(studies)}
    for name, sub in [("balacc6", None), ("balacc4", ROBUST)]:
        da = _balacc(np.einsum("bs,ksij->bkij", w, A), labels, sub).mean(1)
        db = _balacc(np.einsum("bs,ksij->bkij", w, B), labels, sub).mean(1)
        d = da - db
        point = _balacc(A.sum(1), labels, sub).mean() - _balacc(B.sum(1), labels, sub).mean()
        out[name] = {"diff": round(float(point), 4),
                     "ci_low": round(float(np.percentile(d, 2.5)), 4),
                     "ci_high": round(float(np.percentile(d, 97.5)), 4)}
    sa = np.nanmean(_balacc(A, labels), axis=0)                 # per study, mean over seeds
    sb = np.nanmean(_balacc(B, labels), axis=0)
    dif = sa - sb
    nz = dif[np.abs(dif) > 1e-12]
    out["per_study"] = {"n_better": int((dif > 1e-12).sum()), "n_worse": int((dif < -1e-12).sum()),
                        "n_tied": int((np.abs(dif) <= 1e-12).sum()),
                        "wilcoxon_p": (round(float(wilcoxon(nz).pvalue), 4) if len(nz) >= 5
                                       else None)}
    return out
