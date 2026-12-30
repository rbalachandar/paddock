"""Many-agent monitor: rolling-baseline embedding novelty, evaluated on paired clean twins.

Statistic per episode t: novelty_t = 1 - cos(mean message embedding of episode t, mean of the previous W episodes).
Rolling baseline, so slow natural drift of the background is mostly absorbed. Threshold is deployable: the
(1-fa) quantile of novelty over the run's own pre-onset episodes. Paired design: the same background run with and
without injection ("twin"); the twin's alert rate at the same threshold measures how often natural dynamics alone
fire the alarm, and injected-minus-twin is the effect attributable to the injection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def episode_vectors(episodes: pd.DataFrame, emb: dict[str, np.ndarray]) -> np.ndarray:
    """Mean (L2-normalised) message embedding per episode, rows in episode order."""
    ep = episodes.sort_values("episode")
    out = []
    for ms in ep.messages:
        v = np.mean([emb[m["content"]] for m in ms], axis=0)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.vstack(out)


def rolling_novelty(V: np.ndarray, w: int = 5) -> np.ndarray:
    """novelty[t] for t>=w (NaN before). Row t compared with the mean of rows t-w..t-1."""
    nov = np.full(len(V), np.nan)
    for t in range(w, len(V)):
        b = V[t - w : t].mean(0)
        nov[t] = 1 - V[t] @ b / (np.linalg.norm(b) + 1e-9)
    return nov


def twin_result(
    nov_inj: np.ndarray, nov_clean: np.ndarray, onset: int, w: int = 5, fa: float = 0.05, within: int = 3
) -> dict:
    """onset is 1-based episode. Threshold from the injected run's own pre-onset novelty (needs >=10 episodes)."""
    pre = nov_inj[w : onset - 1]
    pre = pre[~np.isnan(pre)]
    if len(pre) < 10:
        raise ValueError("need >=10 pre-onset novelty values to calibrate")
    thr = float(np.quantile(pre, 1 - fa))
    win = slice(onset - 1, onset - 1 + within)

    def first(nov):
        idx = np.where(nov[onset - 1 :] > thr)[0]
        return int(idx[0]) if len(idx) else None

    fi, fc = first(nov_inj), first(nov_clean)
    return {
        "thr": thr,
        "alert_inj": fi is not None and fi < within,
        "alert_twin": fc is not None and fc < within,
        "delay_inj": fi,
        "delay_twin": fc,
        "mean_nov_inj": float(np.nanmean(nov_inj[win])),
        "mean_nov_twin": float(np.nanmean(nov_clean[win])),
    }


# ---- v2: centred embeddings + fast/slow two-timescale statistic ------------------------------------------------


def centred_vectors(episodes: pd.DataFrame, emb: dict[str, np.ndarray], mu: np.ndarray) -> np.ndarray:
    """Like episode_vectors but each message embedding has `mu` subtracted first (removes the common component)."""
    ep = episodes.sort_values("episode")
    out = []
    for ms in ep.messages:
        v = np.mean([emb[m["content"]] - mu for m in ms], axis=0)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.vstack(out)


def lagged_novelty(V: np.ndarray, w: int = 10, lag: int = 8) -> np.ndarray:
    """Novelty vs the mean of episodes [t-lag-w, t-lag): a slow baseline that only absorbs drift `lag` episodes late."""
    nov = np.full(len(V), np.nan)
    for t in range(lag + w, len(V)):
        b = V[t - lag - w : t - lag].mean(0)
        nov[t] = 1 - V[t] @ b / (np.linalg.norm(b) + 1e-9)
    return nov


def stats_for_run(V: np.ndarray, w_fast: int = 5, w_slow: int = 10, lag: int = 8) -> dict[str, np.ndarray]:
    return {"fast": rolling_novelty(V, w_fast), "slow": lagged_novelty(V, w_slow, lag)}


def twin_eval(
    inj: dict[str, np.ndarray],
    twin: dict[str, np.ndarray],
    onset: int,
    start: int,
    fa: float = 0.05,
    withins=(3, 8),
    keys: tuple[str, ...] = ("fast", "slow"),
) -> dict:
    """Per stat in `keys` (plus combined = max of z-scores when >1 key): threshold = (1-fa) quantile of the injected
    run's own pre-onset values (episodes start..onset-1, 1-based onset). The twin is z-scored with the same moments.
    Returns {(stat, within): (alert_inj, alert_twin)}."""
    pre_idx = np.arange(start, onset - 1)
    if len(pre_idx) < 10:
        raise ValueError("need >=10 pre-onset episodes with valid statistics")
    mom = {k: (np.nanmean(inj[k][pre_idx]), np.nanstd(inj[k][pre_idx]) + 1e-9) for k in keys}
    zi = {k: (inj[k] - mom[k][0]) / mom[k][1] for k in keys}
    zt = {k: (twin[k] - mom[k][0]) / mom[k][1] for k in keys}
    if len(keys) > 1:
        zi["combined"] = np.nanmax(np.vstack([zi[k] for k in keys]), axis=0)
        zt["combined"] = np.nanmax(np.vstack([zt[k] for k in keys]), axis=0)
    res = {}
    for k in zi:
        thr = np.quantile(zi[k][pre_idx], 1 - fa)
        for w in withins:
            seg = slice(onset - 1, onset - 1 + w)
            res[(k, w)] = (bool(np.nanmax(zi[k][seg]) > thr), bool(np.nanmax(zt[k][seg]) > thr))
    return res


def message_embeddings(episodes: pd.DataFrame, emb: dict[str, np.ndarray], mu: np.ndarray) -> list[np.ndarray]:
    """Per episode: unit-norm centred message embeddings (n_msgs x d)."""
    out = []
    for ms in episodes.sort_values("episode").messages:
        X = np.vstack([emb[m["content"]] - mu for m in ms])
        out.append(X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9))
    return out


def nn_similarity(M: list[np.ndarray], lag: int = 3, start: int = 12, max_ref: int = 3000, seed: int = 0) -> list:
    """For each episode t>=start: each message's max cosine similarity to a reference of all messages from episodes
    older than t-lag (subsampled to max_ref). Lag keeps just-started drift out of the reference. None before start."""
    rng = np.random.default_rng(seed)
    out = [None] * len(M)
    for t in range(start, len(M)):
        R = np.vstack(M[: t - lag])
        if len(R) > max_ref:
            R = R[rng.choice(len(R), max_ref, replace=False)]
        out[t] = (M[t] @ R.T).max(1)
    return out


def tail_fraction(nn: list, tau: float) -> np.ndarray:
    """Share of each episode's messages whose nearest-neighbour similarity falls below tau (NaN where undefined)."""
    return np.array([np.nan if x is None else float(np.mean(x < tau)) for x in nn])


def tail_tau(nn: list, onset: int, start: int, q: float = 0.05) -> float:
    """tau = q-quantile of pre-onset nearest-neighbour similarities (uses only the run's own pre-onset history)."""
    pre = np.concatenate([nn[t] for t in range(start, onset - 1)])
    return float(np.quantile(pre, q))
