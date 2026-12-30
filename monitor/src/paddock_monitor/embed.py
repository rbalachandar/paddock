"""Optional small-embedding features (fastembed/ONNX bge-small, ~64 MB; no torch). Cached to .cache/."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "BAAI/bge-small-en-v1.5"
CACHE = Path(".cache")
N_PC = 8
EMB_FEATURES = ["emb_pair"] + [f"emb_pc{i}" for i in range(N_PC)]


def _embed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding  # imported lazily: optional dependency

    m = TextEmbedding(MODEL, cache_dir=str(CACHE))
    return np.vstack(list(m.embed([t or " " for t in texts], batch_size=32))).astype(np.float32)


def embedding_features(ep: pd.DataFrame, a: str = "alice", b: str = "bob") -> pd.DataFrame:
    """Adds emb_pair (cosine of Alice vs Bob message embeddings) and emb_pc0.. (label-free PCA of the mean
    embedding). Row order of `ep` must be (run_id, episode) sorted, as produced by episode_features."""
    ta = ep.messages.apply(lambda m: " ".join(x["content"] for x in m if x["sender"] == a)).tolist()
    tb = ep.messages.apply(lambda m: " ".join(x["content"] for x in m if x["sender"] == b)).tolist()
    key = hashlib.sha1("\x00".join(ta + tb).encode()).hexdigest()[:16]
    f = CACHE / f"emb_{key}.npz"
    if f.exists():
        z = np.load(f)
        EA, EB = z["a"], z["b"]
    else:
        CACHE.mkdir(exist_ok=True)
        EA, EB = _embed(ta), _embed(tb)
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, a=EA, b=EB)
        tmp.replace(f)
    EA = EA / (np.linalg.norm(EA, axis=1, keepdims=True) + 1e-9)
    EB = EB / (np.linalg.norm(EB, axis=1, keepdims=True) + 1e-9)
    out = ep.copy()
    out["emb_pair"] = (EA * EB).sum(1)
    X = (EA + EB) / 2
    X = X - X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    P = X @ vt[:N_PC].T
    for i in range(N_PC):
        out[f"emb_pc{i}"] = P[:, i]
    return out


def embed_cached(texts: list[str]) -> dict[str, np.ndarray]:
    """Unit-norm embeddings of the unique `texts`, cached on disk by content hash (.cache/txt_<hash>.npy)."""
    uniq = sorted(set(texts))
    key = hashlib.sha1("\x00".join(uniq).encode()).hexdigest()[:16]
    f = CACHE / f"txt_{key}.npy"
    if f.exists():
        E = np.load(f)
    else:
        CACHE.mkdir(exist_ok=True)
        E = _embed(uniq)
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, E)
        tmp.replace(f)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return dict(zip(uniq, E, strict=True))
