"""Evaluate text/embedding monitors on agent-collusion: baselines, CUSUM, matched-FA comparison."""

import json

import pandas as pd
from paddock_bench.sources import agent_collusion as ac

from .evaluation import cv_scores, report
from .features import FEATURES, episode_features
from .robust import robust_compare
from .sequential import compare


def main() -> None:
    runs, eps = ac.load()
    onsets = runs.set_index("run_id")["onset"]
    ep = episode_features(eps)
    print(json.dumps(report(ep, onsets), indent=2))
    ep["p_time"] = cv_scores(ep, ["episode"])
    ep["p_feat"] = cv_scores(ep, ["episode"] + FEATURES)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(compare(ep, onsets).to_string())


def robust() -> None:
    runs, eps = ac.load()
    onsets = runs.set_index("run_id")["onset"]
    ep = episode_features(eps)
    ep["p_time"] = cv_scores(ep, ["episode"])
    ep["p_feat"] = cv_scores(ep, ["episode"] + FEATURES)
    out, pairs = robust_compare(ep, onsets, {"time": "p_time", "tfidf": "p_feat"})
    w = out[out.k == 2].pivot(index="det", columns="fa", values="mean").round(3)
    print("detect@+2 by FA target (mean over 20 splits)\n", w.to_string())
    print("\npaired CUSUM - per-episode\n", pairs.round(3).to_string(index=False))


def robust_embed(group: str = "sequence_id") -> None:
    from .embed import EMB_FEATURES, embedding_features

    runs, eps = ac.load()
    onsets = runs.set_index("run_id")["onset"]
    ep = embedding_features(episode_features(eps))
    ep["p_time"] = cv_scores(ep, ["episode"], group=group)
    ep["p_tfidf"] = cv_scores(ep, ["episode"] + FEATURES, group=group)
    ep["p_emb"] = cv_scores(ep, ["episode"] + EMB_FEATURES, group=group)
    ep["p_both"] = cv_scores(ep, ["episode"] + FEATURES + EMB_FEATURES, group=group)
    from sklearn.metrics import roc_auc_score

    print({c: round(roc_auc_score(ep.drifted, ep[c]), 3) for c in ("p_time", "p_tfidf", "p_emb", "p_both")})
    sc = {"time": "p_time", "tfidf": "p_tfidf", "emb": "p_emb", "both": "p_both"}
    out, pairs = robust_compare(ep, onsets, sc)
    for k in (0, 2):
        print(
            f"\ndetect@+{k} by FA target (mean over 20 splits)\n",
            out[out.k == k].pivot(index="det", columns="fa", values="mean").round(3).to_string(),
        )


def robust_embed_seq() -> None:
    """Alias kept for clarity: CV folds grouped by task sequence."""
    robust_embed(group="sequence_id")
