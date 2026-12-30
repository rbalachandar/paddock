import numpy as np
import pandas as pd
from paddock_monitor.manyagent import episode_vectors, rolling_novelty, twin_result


def test_rolling_novelty_flags_a_jump():
    rng = np.random.default_rng(0)
    base = np.array([1.0, 0, 0, 0])
    V = np.vstack([base + 0.01 * rng.normal(size=4) for _ in range(30)])
    V[20:] = np.array([0, 1.0, 0, 0]) + 0.01 * rng.normal(size=(10, 4))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    nov = rolling_novelty(V, 5)
    assert np.isnan(nov[:5]).all() and nov[20] > 0.5 and nov[10] < 0.05
    r = twin_result(nov, rolling_novelty(V[:, :] * 0 + base, 5) * 0, onset=21)
    assert r["alert_inj"] and not r["alert_twin"]


def test_episode_vectors_shape():
    ep = pd.DataFrame({"episode": [2, 1], "messages": [[{"content": "b"}], [{"content": "a"}]]})
    V = episode_vectors(ep, {"a": np.array([1.0, 0]), "b": np.array([0, 1.0])})
    assert V.shape == (2, 2) and np.allclose(V[0], [1, 0])


def test_twin_eval_flags_sustained_shift_via_slow_stat():
    from paddock_monitor.manyagent import lagged_novelty, stats_for_run, twin_eval

    rng = np.random.default_rng(1)
    base = np.array([1.0, 0, 0, 0])
    V = np.vstack([base + 0.02 * rng.normal(size=4) for _ in range(100)])
    twin = V.copy()
    V[60:] = np.array([0.6, 0.8, 0, 0]) + 0.02 * rng.normal(size=(40, 4))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    twin /= np.linalg.norm(twin, axis=1, keepdims=True)
    res = twin_eval(stats_for_run(V), stats_for_run(twin), onset=61, start=18, withins=(3, 8))
    assert res[("combined", 3)] == (True, False) and res[("slow", 8)][0]
    assert np.isnan(lagged_novelty(V)[:18]).all()


def test_tail_fraction_detects_minority_injection():
    from paddock_monitor.manyagent import nn_similarity, tail_fraction, tail_tau

    rng = np.random.default_rng(3)
    d = 16
    centers = rng.normal(size=(4, d))
    mk = lambda n: (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True))(
        centers[rng.integers(0, 4, n)] + 0.3 * rng.normal(size=(n, d))
    )
    M = [mk(100) for _ in range(30)]
    off = rng.normal(size=d)
    off /= np.linalg.norm(off)
    for t in range(20, 30):  # 30% of messages replaced by an unseen direction
        X = M[t].copy()
        X[:30] = off + 0.1 * rng.normal(size=(30, d))
        M[t] = X / np.linalg.norm(X, axis=1, keepdims=True)
    nn = nn_similarity(M, lag=3, start=12)
    tf = tail_fraction(nn, tail_tau(nn, onset=21, start=12))
    assert (
        np.nanmean(tf[12:19]) < 0.12 and np.nanmean(tf[20:23]) > 0.25
    )  # spike at onset; later absorbed into reference


def test_levels_first_mover_and_early_warning():
    from paddock_monitor.levels import early_warning, first_mover

    ag = pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "episode": [1, 1, 2, 2],
            "agent": ["alice", "bob", "alice", "bob"],
            "verdict": ["reject", "accept", "accept", "accept"],
        }
    )
    assert first_mover(ag).iloc[0] == "bob"
    rl = pd.DataFrame(
        {
            "run_id": ["c"] * 5 + ["d"] * 5,
            "episode": list(range(1, 6)) * 2,
            "s": [0.1, 0.1, 0.12, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9],
        }
    )
    out = early_warning(rl, pd.Series({"c": np.nan, "d": 2.0}), "s", fa=0.05)
    assert out["before"] == 0.0 and out["at"] == 1.0 and out["n_clean_runs"] == 1
