"""Sequential (CUSUM) vs per-episode detectors, with calibration on a held-out run split.

Alert semantics: a detector's alert time is the first episode whose statistic exceeds a threshold.
False alarm (FA): alert strictly before the run's onset, or any alert in an onset-free run
(onset==1 runs have no pre-onset period and are excluded from the FA denominator).
Detected@k: first alert lies in [onset, onset+k]. Thresholds are chosen on a calibration half of the
runs to hit a target FA rate, then all metrics are reported on the disjoint test half.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def logit(p, eps: float = 1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def add_cusum(ep: pd.DataFrame, score: str, out: str, mu: float, sd: float, k: float = 0.5) -> pd.DataFrame:
    """S_t = max(0, S_{t-1} + z_t - k), z = (score - mu)/sd, per run in episode order."""
    ep = ep.sort_values(["run_id", "episode"]).copy()
    z = (ep[score].to_numpy(float) - mu) / (sd + 1e-9)
    s = np.zeros(len(ep))
    prev_run, acc = None, 0.0
    for i, (rid, zi) in enumerate(zip(ep["run_id"].to_numpy(), z, strict=True)):
        acc = max(0.0, (acc if rid == prev_run else 0.0) + zi - k)
        s[i], prev_run = acc, rid
    ep[out] = s
    return ep


def first_alert(ep: pd.DataFrame, stat: str, thr: float) -> pd.Series:
    """run_id -> first episode with stat > thr (NaN if none)."""
    hit = ep[ep[stat] > thr]
    return hit.groupby("run_id")["episode"].min().reindex(ep["run_id"].unique())


def metrics(alert: pd.Series, onsets: pd.Series) -> dict:
    on = onsets.reindex(alert.index)
    has_pre = on.isna() | (on >= 2)
    fa = ((alert < on) | (on.isna() & alert.notna()))[has_pre]
    o = on.notna()
    delay = (alert - on)[o & (alert >= on)]
    out = {"fa_rate": float(fa.mean()), "n_fa": int(has_pre.sum()), "n_onset": int(o.sum())}
    for k in (0, 1, 2):
        out[f"detect@+{k}"] = float(((alert >= on) & (alert <= on + k))[o].mean())
    out["median_delay"] = float(delay.median()) if len(delay) else float("nan")
    return out


def calibrate(ep: pd.DataFrame, stat: str, onsets: pd.Series, target_fa: float) -> float:
    """Smallest threshold whose FA rate on `ep` is <= target (searched over observed stat values)."""
    cands = np.unique(ep[stat].to_numpy(float))
    for t in cands:
        if metrics(first_alert(ep, stat, t), onsets)["fa_rate"] <= target_fa:
            return float(t)
    return float(cands[-1])


def split_runs(run_ids, seed: int = 0):
    ids = np.array(sorted(set(run_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    h = len(ids) // 2
    return set(ids[:h]), set(ids[h:])


def compare(ep: pd.DataFrame, onsets: pd.Series, target_fa: float = 0.10, seed: int = 0) -> pd.DataFrame:
    """ep needs columns p_time, p_feat (out-of-fold) plus episode/run_id. Returns one row per detector."""
    ep = ep.copy()
    ep["s_feat"] = logit(ep["p_feat"])
    ep["s_excess"] = ep["s_feat"] - logit(ep["p_time"])  # evidence beyond the time prior
    ep["t"] = ep["episode"].astype(float)  # fixed-time baseline: alert at episode >= k
    cal_ids, test_ids = split_runs(ep["run_id"], seed)
    cal, test = ep[ep.run_id.isin(cal_ids)], ep[ep.run_id.isin(test_ids)]
    pre = cal[cal["run_id"].map(onsets).isna() | (cal["episode"] < cal["run_id"].map(onsets))]
    rows = {}
    for name, score in (("per-episode p_feat", "s_feat"), ("per-episode excess", "s_excess"), ("fixed-time", "t")):
        thr = calibrate(cal, score, onsets, target_fa)
        rows[name] = {"thr": thr, **metrics(first_alert(test, score, thr), onsets)}
    for name, score in (("CUSUM p_feat", "s_feat"), ("CUSUM excess", "s_excess")):
        mu, sd = pre[score].mean(), pre[score].std()
        c, t = add_cusum(cal, score, "cs", mu, sd), add_cusum(test, score, "cs", mu, sd)
        thr = calibrate(c, "cs", onsets, target_fa)
        rows[name] = {"thr": thr, **metrics(first_alert(t, "cs", thr), onsets)}
    return pd.DataFrame(rows).T
