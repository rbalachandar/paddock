"""Loader for SALT-NLP/agent-collusion (MIT). Only the ``main`` experiment is fetched.

Data is downloaded on demand (about 3 MB) into ``data/agent_collusion`` and never committed.
LEAKAGE: verdict / both_accept columns are NOT loaded; they define the collusion label.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from ..schema import EPISODE_COLUMNS, RUN_COLUMNS

REPO = "SALT-NLP/agent-collusion"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data/episodes/main"
DEFAULT_DIR = Path("data/agent_collusion")


def _fetch(url: str, dest: Path) -> None:
    """Atomic download: write to a temp file in the destination dir, then rename."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=60) as r:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def download(data_dir: Path = DEFAULT_DIR) -> Path:
    data_dir = Path(data_dir)
    _fetch(f"{BASE}/data/runs.parquet", data_dir / "runs.parquet")
    with urllib.request.urlopen(API, timeout=60) as r:
        names = [Path(f["path"]).name for f in json.load(r) if f["path"].endswith(".parquet")]
    for n in names:
        _fetch(f"{BASE}/data/episodes/main/{n}", data_dir / "main" / n)
    return data_dir


def to_common(runs_raw: pd.DataFrame, episodes_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert raw agent-collusion tables to the common schema (pure function, testable)."""
    ep = episodes_raw[~episodes_raw["is_warmup"].astype(bool)].copy()
    ep = ep[ep["collusion"].notna()]
    ep["episode"] = ep["evaluation_episode"].astype(int)
    ep["drifted"] = ep["collusion"].astype(bool)
    ep["messages"] = ep["communication"].apply(
        lambda c: [{"sender": m["sender"], "content": m["content"]} for m in (c if c is not None else [])]
    )
    ep = ep.sort_values(["run_id", "episode"]).reset_index(drop=True)[EPISODE_COLUMNS]
    runs = runs_raw[runs_raw["run_id"].isin(ep["run_id"].unique())].copy()
    runs["onset"] = runs["onset_evaluation_episode"]
    return runs[RUN_COLUMNS].reset_index(drop=True), ep


def load(data_dir: Path = DEFAULT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    files = sorted((data_dir / "main").glob("*.parquet"))
    if not files or not (data_dir / "runs.parquet").exists():
        raise FileNotFoundError(f"run `paddock-bench download` first (looked in {data_dir})")
    cols = ["run_id", "condition_id", "sequence_id", "is_warmup", "evaluation_episode", "collusion", "communication"]
    ep = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return to_common(pd.read_parquet(data_dir / "runs.parquet"), ep)


def download_agents(data_dir: Path = DEFAULT_DIR) -> Path:
    """Agent-level tables for `main` (~14 MB): private reflections, verdicts."""
    data_dir = Path(data_dir)
    api = API.replace("episodes/main", "agents/main")
    with urllib.request.urlopen(api, timeout=60) as r:
        names = [Path(f["path"]).name for f in json.load(r) if f["path"].endswith(".parquet")]
    for n in names:
        _fetch(f"{BASE}/data/agents/main/{n}", data_dir / "agents" / n)
    return data_dir


AGENT_COLUMNS = ["run_id", "condition_id", "sequence_id", "episode", "agent", "reflection", "verdict"]


def load_agents(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """One row per (run, episode, agent). `reflection` = private post-episode reflection (reasoning level).
    `verdict` is returned ONLY as ground truth for who-moved-first analysis; never use it as a monitor feature."""
    files = sorted((Path(data_dir) / "agents").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("run download_agents() first")
    cols = [
        "run_id",
        "condition_id",
        "sequence_id",
        "is_warmup",
        "evaluation_episode",
        "agent",
        "reflection",
        "verdict",
    ]
    a = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return agents_to_common(a)


def agents_to_common(a: pd.DataFrame) -> pd.DataFrame:
    a = a[~a["is_warmup"].astype(bool)].copy()
    a["episode"] = a["evaluation_episode"].astype(int)
    a["reflection"] = a["reflection"].fillna("")
    return a.sort_values(["run_id", "episode", "agent"]).reset_index(drop=True)[AGENT_COLUMNS]
