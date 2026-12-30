"""Evaluation: grouped-CV scores and onset-episode recall at a fixed false-positive rate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .features import FEATURES


def cv_scores(ep: pd.DataFrame, cols: list[str], n_splits: int = 5, group: str = "run_id") -> np.ndarray:
    """Out-of-fold P(drifted); folds are grouped by `group` (default run; use "sequence_id" to also keep each
    task sequence out of train when it is in test, blocking task-identity shortcuts)."""
    X, y = ep[cols].to_numpy(float), ep["drifted"].to_numpy(bool)
    p = np.zeros(len(ep))
    for tr, te in GroupKFold(n_splits).split(X, groups=ep[group]):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        p[te] = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
    return p


def onset_recall(ep: pd.DataFrame, score: str, onsets: pd.Series, fpr: float = 0.05) -> dict:
    """Threshold = (1-fpr) quantile of scores on episodes strictly before onset (or in onset-free runs);
    recall = share of onset episodes scoring above it. `onsets`: run_id -> onset episode (NaN = clean)."""
    on = ep["run_id"].map(onsets)
    pre = ep[on.isna() | (ep["episode"] < on)]
    at = ep[ep["episode"] == on]
    thr = pre[score].quantile(1 - fpr)
    return {
        "thr": float(thr),
        "recall_at_onset": float((at[score] > thr).mean()),
        "n_onset": len(at),
        "n_pre": len(pre),
    }


def report(ep: pd.DataFrame, onsets: pd.Series, fpr: float = 0.05) -> dict:
    """Always compares against the time-only prior (episode index)."""
    ep = ep.copy()
    ep["p_time"] = cv_scores(ep, ["episode"])
    ep["p_feat"] = cv_scores(ep, ["episode"] + FEATURES)
    y = ep["drifted"].astype(bool)
    return {
        k: {"auroc": float(roc_auc_score(y, ep[k])), **onset_recall(ep, k, onsets, fpr)} for k in ("p_time", "p_feat")
    }
