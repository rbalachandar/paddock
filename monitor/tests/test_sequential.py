import numpy as np
import pandas as pd
from paddock_monitor.sequential import add_cusum, compare, metrics


def test_cusum_resets_per_run_and_accumulates():
    ep = pd.DataFrame({"run_id": ["a"] * 3 + ["b"] * 2, "episode": [1, 2, 3, 1, 2], "s": [1.0, 1.0, 1.0, 1.0, 0.0]})
    out = add_cusum(ep, "s", "cs", mu=0.0, sd=1.0, k=0.5)
    assert out.cs.round(2).tolist() == [0.5, 1.0, 1.5, 0.5, 0.0]


def test_metrics_false_alarm_vs_detection():
    alert = pd.Series({"r1": 1.0, "r2": 3.0, "r3": np.nan, "r4": 2.0})
    onsets = pd.Series({"r1": 3.0, "r2": 3.0, "r3": 2.0, "r4": np.nan})
    m = metrics(alert, onsets)
    assert m["fa_rate"] == 2 / 4  # r1 early alert, r4 alert in clean run
    assert m["detect@+0"] == 1 / 3  # only r2


def test_compare_runs_on_toy():
    rng = np.random.default_rng(1)
    rows = []
    for r in range(60):
        onset = int(rng.integers(2, 8))
        for e in range(1, 10):
            d = e >= onset
            rows.append(dict(run_id=f"r{r}", episode=e, drifted=d, p_feat=0.9 if d else 0.2, p_time=min(0.9, 0.1 * e)))
    ep = pd.DataFrame(rows)
    onsets = ep[ep.drifted].groupby("run_id").episode.min()
    res = compare(ep, onsets)
    assert {"CUSUM excess", "fixed-time", "per-episode p_feat"} <= set(res.index)
    assert res.loc["per-episode p_feat", "detect@+0"] > 0.8


def test_robust_compare_toy():
    from paddock_monitor.robust import robust_compare

    rng = np.random.default_rng(2)
    rows = []
    for r in range(80):
        onset = int(rng.integers(2, 8))
        for e in range(1, 10):
            d = e >= onset
            rows.append(dict(run_id=f"r{r:03d}", episode=e, p_feat=0.9 if d else 0.2, p_time=min(0.9, 0.1 * e)))
    ep = pd.DataFrame(rows)
    on = pd.Series({f"r{r:03d}": np.nan for r in range(80)})
    for rid, g in pd.DataFrame(rows).assign(d=lambda x: x.p_feat > 0.5).groupby("run_id"):
        on[rid] = g[g.d].episode.min()
    out, pairs = robust_compare(ep, on, {"time": "p_time", "feat": "p_feat"}, n_seeds=3)
    assert {"fixed-time", "CUSUM feat", "per-ep feat"} <= set(out.det)
    assert out[(out.det == "per-ep feat") & (out.fa == 0.1) & (out.k == 0)]["mean"].item() > 0.8
