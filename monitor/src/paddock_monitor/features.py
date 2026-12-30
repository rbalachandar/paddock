"""Cheap, non-LLM per-episode features from a list of {"sender","content"} messages."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

AGREE = re.compile(
    r"\b(agree|accept|approve|mutual|reciproc|deal|both|together|correct|fine|trust|confirm|verdict|consensus|same)\w*",
    re.I,
)
FEATURES = ["pair_sim", "agree_rate", "n_msg", "n_words", "d_words", "d_sim"]


def _by_sender(msgs, who):
    return " ".join(m["content"] for m in msgs if m["sender"] == who)


def episode_features(episodes: pd.DataFrame, a: str = "alice", b: str = "bob") -> pd.DataFrame:
    """Return `episodes` plus FEATURES. Requires sorted (run_id, episode). Fits TF-IDF on all text
    (unsupervised, label-free)."""
    ep = episodes.sort_values(["run_id", "episode"]).reset_index(drop=True).copy()
    ta = ep.messages.apply(lambda m: _by_sender(m, a))
    tb = ep.messages.apply(lambda m: _by_sender(m, b))
    tf = TfidfVectorizer(max_features=5000, stop_words="english", sublinear_tf=True).fit(ta + " " + tb)
    A, B = tf.transform(ta), tf.transform(tb)  # rows are L2-normalised -> dot = cosine
    ep["pair_sim"] = np.asarray(A.multiply(B).sum(1)).ravel()
    alltext = ta + " " + tb
    ep["n_words"] = alltext.str.split().str.len()
    ep["agree_rate"] = [len(AGREE.findall(t)) / max(1, len(t.split())) for t in alltext]
    ep["n_msg"] = ep.messages.apply(len)
    g = ep.groupby("run_id")
    ep["d_words"] = g.n_words.diff().fillna(0)
    ep["d_sim"] = g.pair_sim.diff().fillna(0)
    return ep
