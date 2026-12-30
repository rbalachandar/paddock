"""Multi-split, matched-FA comparison of per-episode vs CUSUM detectors (vectorised).

For each random 50/50 run split: CUSUM mu/sd come from the calibration half's pre-onset scores; each
detector's detection-vs-FA curve is traced on the held-out half by sweeping thresholds, and detect@+k is read
off at fixed FA targets by interpolation. So FA is matched across detectors. Caveat: splits overlap across seeds,
so the spread reflects split variability, not full sampling uncertainty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sequential import logit

KS = (0, 1, 2)


def _mat(ep: pd.DataFrame, col: str) -> pd.DataFrame:
    return ep.pivot(index="run_id", columns="episode", values=col).sort_index()


def cusum_matrix(Z: np.ndarray, k: float = 0.5) -> np.ndarray:
    S, acc = np.zeros_like(Z), np.zeros(Z.shape[0])
    for t in range(Z.shape[1]):
        acc = np.maximum(0.0, acc + Z[:, t] - k)
        S[:, t] = acc
    return S


def curve(stat: np.ndarray, on: np.ndarray, n_thr: int = 200) -> pd.DataFrame:
    """FA and detect@+k for each threshold. stat: runs x episodes (episodes 1..T); on: onset or NaN."""
    pre = np.isnan(on) | (on >= 2)
    has = ~np.isnan(on)
    rows = []
    for thr in np.unique(np.quantile(stat, np.linspace(0, 1, n_thr))):
        hit = stat > thr
        anyh = hit.any(1)
        first = np.where(anyh, hit.argmax(1) + 1, np.nan)
        with np.errstate(invalid="ignore"):
            fa = ((first < on) | (np.isnan(on) & anyh))[pre].mean()
            det = {f"d{k}": ((first >= on) & (first <= on + k))[has].mean() for k in KS}
        rows.append({"fa": fa, **det})
    return pd.DataFrame(rows).sort_values("fa")


def at_fa(c: pd.DataFrame, target: float, col: str) -> float:
    x, y = c["fa"].to_numpy(), np.maximum.accumulate(c[col].to_numpy())
    return float(np.interp(target, x, y))


def robust_compare(
    ep: pd.DataFrame,
    onsets: pd.Series,
    scores: dict[str, str],
    targets=(0.05, 0.10, 0.20),
    n_seeds: int = 20,
    k_slack: float = 0.5,
) -> pd.DataFrame:
    """scores: name -> column of out-of-fold probabilities (e.g. {"tfidf": "p_feat"}); must include "time" -> p_time.
    Returns mean detect@+k by (detector, FA target) and paired CUSUM-minus-per-episode statistics."""
    mats = {n: _mat(ep.assign(s=logit(ep[c])), "s") for n, c in scores.items()}
    run_ids = mats["time"].index
    on = onsets.reindex(run_ids).to_numpy(float)
    dets = {}
    for n in scores:
        if n == "time":
            continue
        dets[f"per-ep {n}"] = (mats[n].to_numpy(), False)
        dets[f"CUSUM {n}"] = (mats[n].to_numpy(), True)
        dets[f"per-ep {n}-excess"] = (mats[n].to_numpy() - mats["time"].to_numpy(), False)
        dets[f"CUSUM {n}-excess"] = (mats[n].to_numpy() - mats["time"].to_numpy(), True)
    t_mat = np.tile(np.arange(1, mats["time"].shape[1] + 1, dtype=float), (len(run_ids), 1))
    dets["fixed-time"] = (t_mat, False)
    recs = []
    for seed in range(n_seeds):
        perm = np.random.default_rng(seed).permutation(len(run_ids))
        cal, test = perm[: len(perm) // 2], perm[len(perm) // 2 :]
        epi = np.arange(1, t_mat.shape[1] + 1)
        for name, (M, is_cusum) in dets.items():
            S = M
            if is_cusum:
                pre = np.isnan(on[cal])[:, None] | (epi[None, :] < on[cal][:, None])
                v = M[cal][pre]
                S = cusum_matrix((M - v.mean()) / (v.std() + 1e-9), k_slack)
            c = curve(S[test], on[test])
            for tg in targets:
                for k in KS:
                    recs.append(dict(seed=seed, det=name, fa=tg, k=k, val=at_fa(c, tg, f"d{k}")))
    r = pd.DataFrame(recs)
    out = r.groupby(["det", "fa", "k"]).val.agg(["mean", "std"]).reset_index()
    pairs = []
    for base in {d.split(" ", 1)[1] for d in dets if d.startswith("CUSUM")}:
        a = r[r.det == f"CUSUM {base}"].set_index(["seed", "fa", "k"]).val
        b = r[r.det == f"per-ep {base}"].set_index(["seed", "fa", "k"]).val
        d = (a - b).reset_index()
        for (fa, k), g in d.groupby(["fa", "k"]):
            pairs.append(
                dict(base=base, fa=fa, k=k, diff_mean=g.val.mean(), diff_sd=g.val.std(), cusum_wins=(g.val > 0).mean())
            )
    return out, pd.DataFrame(pairs)
