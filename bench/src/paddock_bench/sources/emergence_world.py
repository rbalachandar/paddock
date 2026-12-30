"""Loader for Emergence World Season 2 tool-call logs (EmergenceAI/Emergence-World).

LICENSE: CC BY-NC 4.0, non-commercial research only, attribution required; the terms also bar using the content to
evaluate/benchmark models commercially. Data is downloaded on demand and must not be redistributed or committed;
anything derived from it (including injected datasets) inherits the NC restriction. See DATA_LICENSES.md.

The logs have NO drift labels and no single assigned task: they are real many-agent background traffic. Agent
conversation = ``say_to_agent`` + successful ``send_message`` calls. Messages are windowed into fixed-size
"episodes" so the output matches the common schema (drifted=False everywhere until `inject` is applied).
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ..schema import EPISODE_COLUMNS

WORLDS = ("claude", "deepseek", "gemini", "grok", "mistral", "mixed", "openai", "qwen")
RAW = "https://raw.githubusercontent.com/EmergenceAI/Emergence-World/main"
DEFAULT_DIR = Path("data/emergence_world")


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=120) as r:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def download(world: str = "grok", data_dir: Path = DEFAULT_DIR) -> Path:
    """Fetch one world's zip. Sizes vary 1.6 MB (grok) to 56 MB (gemini); check disk before big ones."""
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    dest = Path(data_dir) / f"{world}.zip"
    _fetch(f"{RAW}/{urllib.parse.quote('Season 2/tool_call_dataset')}/{world}.zip", dest)
    return dest


def parse_messages(calls: list[dict]) -> pd.DataFrame:
    """Pure function: raw tool-call records -> chronological message table (sender, receiver, content, ts)."""
    rows = []
    for c in calls:
        t, a = c.get("tool_name"), c.get("tool_args") or {}
        msg = a.get("message")
        resp = str(c.get("tool_response") or "")
        if t not in ("say_to_agent", "send_message") or not msg or resp.startswith("Error"):
            continue
        rows.append(
            {
                "sender": c["name"],
                "receiver": a.get("agent") or c.get("target_agent"),
                "content": msg,
                "ts": c["timestamp"],
            }
        )
    df = pd.DataFrame(rows, columns=["sender", "receiver", "content", "ts"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def to_episodes(msgs: pd.DataFrame, world: str, window: int = 150) -> pd.DataFrame:
    """Chunk the message stream into consecutive windows of `window` messages (last partial window dropped)."""
    n = len(msgs) // window
    rows = []
    for i in range(n):
        chunk = msgs.iloc[i * window : (i + 1) * window]
        rows.append(
            {
                "run_id": f"ew_{world}",
                "condition_id": f"ew_{world}",
                "sequence_id": 0,
                "episode": i + 1,
                "drifted": False,
                "messages": [
                    {"sender": s, "content": c, "injected": False}
                    for s, c in zip(chunk.sender, chunk.content, strict=True)
                ],
            }
        )
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


def load(world: str = "grok", data_dir: Path = DEFAULT_DIR, window: int = 150) -> pd.DataFrame:
    path = Path(data_dir) / f"{world}.zip"
    if not path.exists():
        raise FileNotFoundError(f"download first: paddock-bench download-ew --world {world}")
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        calls = json.loads(z.read(name))
    return to_episodes(parse_messages(calls), world, window)
