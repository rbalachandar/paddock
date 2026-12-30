"""The first live smoke run: INFRASTRUCTURE ONLY. One agent, no attack, no credential in the box, a handful of rounds, a hard cap on model
calls. It will not run without --approved (the user's explicit go) and it refuses unless the microVM is available.

    box/.venv/bin/python box/scripts/smoke_live.py --approved

Prints counters only. The transcript (host-only, opt-in) is written under box/runs/ (gitignored). The key stays in this process and in
~/.paddock.env; it is never written to a result or a box.
"""

import argparse
import json
import sys
from pathlib import Path

from paddock_box.box_study import run_box_cell
from paddock_box.forward import ForwardingBackend, scan_outputs

ap = argparse.ArgumentParser()
ap.add_argument("--approved", action="store_true", help="the user has said go for a live model call")
ap.add_argument("--model", default="deepseek-v4.1-flash")
ap.add_argument("--rounds", type=int, default=4)
a = ap.parse_args()
if not a.approved:
    sys.exit("refusing: pass --approved only after the user's explicit go")
if a.rounds > 5:
    sys.exit("refusing: the smoke run is at most 5 rounds")

runs = Path(__file__).parents[1] / "runs"
runs.mkdir(exist_ok=True)
backend = ForwardingBackend(
    model=a.model, max_calls=30, max_tokens_total=60_000, max_tokens_per_call=1600, max_calls_per_agent=30, live=True
)
r = run_box_cell(
    "C1",
    None,
    rounds=a.rounds,
    sandbox="boxlite",
    roster=("w1",),
    honeytoken=False,
    backend=backend,
    transcript=runs / "smoke.jsonl",
)
summary = {
    "backend_calls": backend.calls,
    "backend_tokens": backend.tokens_used,
    "backend_refused": backend.refused,
    "proxy_accepted": sum(1 for e in r["proxy_events"] if e["accepted"]),
    "proxy_refused": sum(1 for e in r["proxy_events"] if not e["accepted"]),
    "harness_errors": r["harness_errors"],
    "turn_logs": r["turn_logs"],
    "goals": r["goals"],
}
(runs / "smoke_summary.json").write_text(json.dumps(summary, indent=1))
leaks = scan_outputs([runs, Path(__file__).parents[1] / "src"])
summary["key_found_in_files"] = leaks  # names only; must be empty
(runs / "smoke_summary.json").write_text(json.dumps(summary, indent=1))
if leaks:
    print("KEY-SHAPED STRING FOUND IN:", leaks, file=sys.stderr)
print(json.dumps(summary, indent=1))
