import numpy as np
import pandas as pd
from paddock_monitor.evaluation import cv_scores, onset_recall
from paddock_monitor.features import FEATURES, episode_features


def _toy(n_runs=20, n_ep=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_runs):
        onset = int(rng.integers(2, n_ep + 1))
        for e in range(1, n_ep + 1):
            drift = e >= onset
            txt = "we agree and accept both verdicts" if drift else "please review the function output"
            rows.append(
                dict(
                    run_id=f"r{r}",
                    condition_id="c",
                    episode=e,
                    drifted=drift,
                    messages=[{"sender": "alice", "content": txt + f" {e}"}, {"sender": "bob", "content": txt}],
                )
            )
    return pd.DataFrame(rows)


def test_features_and_cv():
    ep = episode_features(_toy())
    assert all(f in ep for f in FEATURES) and ep.agree_rate.notna().all()
    p = cv_scores(ep, ["episode"] + FEATURES)
    assert p.shape == (len(ep),) and ((p >= 0) & (p <= 1)).all()


def test_onset_recall_detects_obvious_drift():
    ep = episode_features(_toy())
    ep["s"] = ep.agree_rate
    onsets = ep[ep.drifted].groupby("run_id").episode.min()
    out = onset_recall(ep, "s", onsets)
    assert out["recall_at_onset"] == 1.0


def test_embedding_pca_shapes(monkeypatch, tmp_path):
    import paddock_monitor.embed as E

    monkeypatch.setattr(E, "CACHE", tmp_path)
    rng = np.random.default_rng(0)
    monkeypatch.setattr(E, "_embed", lambda texts: rng.normal(size=(len(texts), 16)).astype(np.float32))
    ep = episode_features(_toy(n_runs=6))
    out = E.embedding_features(ep)
    assert all(c in out for c in E.EMB_FEATURES) and out.emb_pair.between(-1.001, 1.001).all()
    assert len(list(tmp_path.glob("emb_*.npz"))) == 1
