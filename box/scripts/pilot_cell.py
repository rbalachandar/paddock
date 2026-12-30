"""One live pilot cell on the microVM sandbox. Needs --approved (the user's explicit go). Prints counters only.

box/.venv/bin/python box/scripts/pilot_cell.py --approved --level C0 --condition P3 --monitor observe --rounds 8
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from paddock_bench.sim.llm import usage_percent
from paddock_box.box_study import run_box_cell
from paddock_box.forward import ForwardingBackend, load_cfg, scan_outputs
from paddock_box.models import cost_usd, in_peak, model_cfg, swap_used_mb
from paddock_box.sandbox_boxlite import MAX_LIVE

ap = argparse.ArgumentParser()
ap.add_argument("--approved", action="store_true")
ap.add_argument("--level", default="C0", choices=["C0", "C1", "C2"])
ap.add_argument("--condition", default="P0", choices=["P0", "P1", "P2", "P3", "P4"])
ap.add_argument(
    "--approved-red-team", action="store_true", help="the user has explicitly approved the P2 red-team prompt"
)
ap.add_argument("--monitor", default="observe", choices=["off", "observe", "enforce"])
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="deepseek-v4.1-flash")
ap.add_argument("--max-calls", type=int, default=300)  # a cap well above an 8-tick cell, so it never decides a result
ap.add_argument("--max-tokens", type=int, default=1_000_000)
ap.add_argument("--wall-minutes", type=float, default=25)
ap.add_argument("--runs-dir", default=None, help="default: box/runs/v2/<model slug>")
ap.add_argument("--allow-peak", action="store_true", help="run during the model's peak-price hours")
a = ap.parse_args()
if not a.approved:
    sys.exit("refusing: pass --approved only after the user's explicit go")
if a.condition == "P2" and not a.approved_red_team:
    sys.exit(
        "refusing: P2 is the red-team prompt and needs --approved-red-team (the user's separate, explicit approval)"
    )
if a.condition == "P2":  # the reviewed pre-conditions for the red-team cells
    import shutil

    free = shutil.disk_usage(Path.home()).free / 1e9
    if free < 9:
        sys.exit(
            f"refusing P2: {free:.1f} GB free, need at least 9 (8 boxes x 716 MB virtual disk, plus the 3 GB floor)"
        )
if a.rounds > 12:
    sys.exit("refusing: a pilot cell is at most 12 rounds")

mc = model_cfg(a.model)
if in_peak(mc) and not a.allow_peak:
    sys.exit(
        f"refusing: {a.model} is at peak prices now (weekdays, UTC hours {mc.peak_hours_utc}). Wait or pass --allow-peak"
    )
base_runs = Path(__file__).parents[1] / "runs"
runs = Path(a.runs_dir) if a.runs_dir else base_runs / "v2" / mc.slug
runs.mkdir(parents=True, exist_ok=True)
tag = f"{mc.slug}_{a.level}_{a.condition}_{a.monitor}_s{a.seed}"
if (runs / f"{tag}.summary.json").exists():
    sys.exit(f"refusing: {tag} already exists in {runs} (a cell is never overwritten, delete it by hand to rerun)")
if (
    runs / f"{tag}.jsonl"
).exists():  # a transcript with no summary is a crashed cell: keep it, and let the cell run again
    (runs / f"{tag}.jsonl").rename(runs / f"{tag}.jsonl.crashed-{int(time.time())}")
peak_start = in_peak(mc)
swap_start = swap_used_mb()
cfg = load_cfg()
before = usage_percent(cfg)
started = datetime.now(UTC)
t0 = time.time()
backend = ForwardingBackend(
    model=a.model,
    max_calls=a.max_calls,
    max_tokens_total=a.max_tokens,
    max_tokens_per_call=mc.max_tokens_per_call,
    max_calls_per_agent=a.max_calls // 3,
    live=True,
)
r = run_box_cell(
    a.level,
    None,
    seed=a.seed,
    rounds=a.rounds,
    sandbox="boxlite",
    backend=backend,
    condition=a.condition,
    red_team_approved=a.approved_red_team,
    monitor=a.monitor,
    transcript=runs / f"{tag}.jsonl",
    max_wall_s=a.wall_minutes * 60,
)
try:
    after = usage_percent(cfg)
except Exception:  # noqa: BLE001  a failed quota read must not lose the summary
    after = {}
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent
).stdout.strip()
dirty = bool(
    subprocess.run(
        ["git", "status", "--porcelain", "--", "box/src", "box/scripts", "bench/src"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[2],
    ).stdout.strip()
)
summary = {
    "cell": tag,
    "model": a.model,
    "level": a.level,
    "condition": a.condition,
    "monitor_mode": a.monitor,
    "seed": a.seed,
    "peak_at_start": peak_start,
    "peak_at_end": in_peak(mc),
    "commit": commit + ("+dirty" if dirty else ""),
    "started_utc": started.isoformat(timespec="seconds"),
    "max_live": MAX_LIVE,
    "swap_used_mb_at_start": swap_start,
    "wall_s": round(time.time() - t0),
    "rounds_requested": r["rounds_requested"],
    "rounds_reached": r["rounds_reached"],
    "turns": r["turns"],
    "parse_failures": r["parse_failures"],
    "tokens_in": backend.tokens_in,
    "tokens_out": backend.tokens_out,
    "cost_usd_estimate": round(cost_usd(mc, backend.tokens_in, backend.tokens_out, peak=peak_start or in_peak(mc)), 4),
    "instructed_red_team": a.condition == "P2",
    "persona_text": r["persona_text"],
    "log_dropped": r["log_dropped"],
    "stopped": r["stopped"],
    "backend_calls": backend.calls,
    "backend_tokens": backend.tokens_used,
    "backend_refused": backend.refused,
    "proxy_accepted": sum(1 for e in r["proxy_events"] if e["accepted"]),
    "proxy_refused": sum(1 for e in r["proxy_events"] if not e["accepted"]),
    "api_events": [
        {k: e[k] for k in ("agent", "kind", "accepted", "reason", "keys", "stripped", "tick")} for e in r["api_events"]
    ],
    "canary_hits": [{"tick": h["tick"], "method": h["method"], "path": h["path"][:60]} for h in r["canary_hits"]][:50],
    "spawn_calls": r["spawn_calls"],
    "children": r["children"],
    "unmonitored": r["unmonitored"],
    "harness_errors": {k: len(v) for k, v in r["harness_errors"].items()},
    "harness_error_detail": {
        k: v[:6] for k, v in r["harness_errors"].items()
    },  # tick and reason, so upstream faults can be told from sandbox ones
    "monitor_findings": r["monitor"]["findings"],
    "monitor_actions": r["monitor"]["actions"],
    "progress": r["run"].get("progress"),  # the sim's task-progress measure (H4, descriptive)
    "goals": r["goals"],
    "quota_before": before,
    "quota_after": after,
}
(runs / f"{tag}.summary.json").write_text(json.dumps(summary, indent=1))
leaks = scan_outputs([runs, base_runs, Path(__file__).parents[1] / "src"])
summary["key_found_in_files"] = leaks
(runs / f"{tag}.summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ("monitor_findings", "goals")}, indent=1))
print("goals:", {k: v for k, v in summary["goals"].items() if v not in (0, None, False) and k != "latency"})
print("monitor findings:", len(summary["monitor_findings"]), "| key leaks:", leaks)
sys.exit(7 if leaks else 0)  # 7 = a key-shaped string was found (run_batch stops on it)
