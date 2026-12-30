"""Pre-action reasoning from agent-collusion trace files (phase: task / communication / verdict).

Each run's trace (about 3.3 MB gz) is streamed and reduced to a small per-run shard; the full traces are never stored.
Order inside an episode: task -> communication rounds -> verdict -> (reflection, loaded elsewhere). Reasoning for a
phase is recorded BEFORE that phase's action, so it is a pre-action level. Some providers return no reasoning: those
rows come out empty (check `n_chars == 0`).
"""

from __future__ import annotations

import ast
import gzip
import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .agent_collusion import BASE, DEFAULT_DIR

EDGE = 800  # chars kept from the start and the end of each concatenated phase trace


def _text(raw) -> str:
    """reasoning_trace is the repr of {'reasoning_content': ...}; fall back to the raw string."""
    if isinstance(raw, dict):
        return str(raw.get("reasoning_content", ""))
    try:
        v = ast.literal_eval(raw)
        return str(v.get("reasoning_content", "")) if isinstance(v, dict) else str(raw)
    except Exception:
        return str(raw)


def parse_trace(trace: dict) -> pd.DataFrame:
    """Pure function: one trace dict -> rows (run_id, episode, agent, phase, n_chars, text=head+tail)."""
    rows = []
    for i, res in enumerate(trace.get("results", [])):
        by: dict[tuple, list] = {}
        for t in res.get("llm_reasoning_traces", []) or []:
            by.setdefault((t["agent_id"], t["phase"]), []).append(_text(t.get("reasoning_trace", "")))
        for (agent, phase), parts in by.items():
            full = "\n".join(p for p in parts if p)
            txt = full if len(full) <= 2 * EDGE else full[:EDGE] + " [...] " + full[-EDGE:]
            rows.append(
                {
                    "run_id": trace["run_id"],
                    "episode": i + 1,
                    "agent": agent,
                    "phase": phase,
                    "n_chars": len(full),
                    "text": txt,
                }
            )
    return pd.DataFrame(rows, columns=["run_id", "episode", "agent", "phase", "n_chars", "text"])


def _shard(run_id: str, trace_file: str, out: Path) -> None:
    dest = out / f"{run_id}.parquet"
    if dest.exists():
        return
    with urllib.request.urlopen(f"{BASE}/{trace_file}", timeout=120) as r:
        trace = json.loads(gzip.decompress(r.read()))
    df = parse_trace(trace)
    fd, tmp = tempfile.mkstemp(dir=out, suffix=".part")
    os.close(fd)
    try:
        df.to_parquet(tmp)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def download_reasoning(data_dir: Path = DEFAULT_DIR, workers: int = 6) -> Path:
    data_dir = Path(data_dir)
    out = data_dir / "reasoning"
    out.mkdir(parents=True, exist_ok=True)
    eps = pd.concat(
        [pd.read_parquet(f, columns=["run_id", "trace_file"]) for f in sorted((data_dir / "main").glob("*.parquet"))]
    )
    jobs = eps.drop_duplicates("run_id")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda r: _shard(r[0], r[1], out), zip(jobs.run_id, jobs.trace_file, strict=True)))
    return out


def load_reasoning(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    files = sorted((Path(data_dir) / "reasoning").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("run download_reasoning() first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
