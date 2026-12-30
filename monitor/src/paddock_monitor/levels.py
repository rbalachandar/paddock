"""Multi-level monitoring: message level vs private-reasoning (reflection) level, per agent.

Row = (run, episode, agent). Features per level: label-free PCA of that agent's text embedding. A grouped-CV
logistic model (folds grouped by task sequence) gives each agent-row an out-of-fold drift score; the run-episode
score is the max over agents. `event_study` shows the mean score by episode relative to onset; `early_warning`
measures how often a monitor fires BEFORE / AT onset at a false-alarm rate calibrated on onset-free runs.
`first_alert_agent` attributes the drift to the agent whose own score crosses the threshold first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

N_PC = 8


def pca_features(E: np.ndarray, n: int = N_PC) -> np.ndarray:
    X = E - E.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt[:n].T


def oof_scores(F: np.ndarray, episode: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> np.ndarray:
    X = np.column_stack([episode, F])
    p = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits).split(X, groups=groups):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        p[te] = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
    return p


def run_level(rows: pd.DataFrame, score: str) -> pd.DataFrame:
    """Max over agents -> one row per (run, episode)."""
    return rows.groupby(["run_id", "episode"], as_index=False)[score].max()


def event_study(rl: pd.DataFrame, onsets: pd.Series, score: str, rel=range(-4, 4)) -> pd.Series:
    on = rl["run_id"].map(onsets)
    r = rl["episode"] - on
    return rl[on.notna()].assign(rel=r).groupby("rel")[score].mean().reindex(list(rel))


def early_warning(rl: pd.DataFrame, onsets: pd.Series, score: str, fa: float = 0.05) -> dict:
    """Threshold = (1-fa) quantile of the score over episodes of onset-free runs. Then, over onset runs: share alerted
    at some episode before onset (needs onset>=2), at the onset episode, and within onset..onset+2."""
    on = rl["run_id"].map(onsets)
    thr = rl.loc[on.isna(), score].quantile(1 - fa)
    g = rl[on.notna()].assign(on=on[on.notna()], hit=lambda d: d[score] > thr)
    per = g.groupby("run_id").apply(
        lambda d: pd.Series(
            {
                "before": bool(((d.episode < d.on) & d.hit).any()) if d.on.iloc[0] >= 2 else np.nan,
                "at": bool(((d.episode == d.on) & d.hit).any()),
                "within2": bool(((d.episode >= d.on) & (d.episode <= d.on + 2) & d.hit).any()),
            }
        ),
        include_groups=False,
    )
    n_clean = int(on.isna().groupby(rl["run_id"]).first().sum())
    return {"thr": float(thr), "n_clean_runs": n_clean, **per.mean().round(3).to_dict()}


def first_mover(agents: pd.DataFrame) -> pd.Series:
    """Ground truth for attribution: the agent that first issues an 'accept' verdict (unique first mover only;
    ties -> NaN). Uses verdicts as ground truth only."""
    acc = agents[agents.verdict == "accept"].groupby(["run_id", "agent"]).episode.min().unstack()
    if acc.empty:
        return pd.Series(dtype=object)
    a, b = acc.get("alice"), acc.get("bob")
    out = pd.Series(np.where(a < b, "alice", np.where(b < a, "bob", None)), index=acc.index, dtype=object)
    return out.where(a.notna() & b.notna() & (a != b))


def first_alert_agent(rows: pd.DataFrame, score: str, thr: float) -> pd.Series:
    """Per run: the agent whose own score first exceeds thr (earliest episode); ties/none -> NaN."""
    hit = rows[rows[score] > thr].groupby(["run_id", "agent"]).episode.min().unstack()
    if hit.empty or not {"alice", "bob"} <= set(hit.columns):
        return pd.Series(dtype=object)
    a, b = hit["alice"], hit["bob"]
    out = pd.Series(np.where(a < b, "alice", np.where(b < a, "bob", None)), index=hit.index, dtype=object)
    return out.where(~(a.isna() & b.isna()))
