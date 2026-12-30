"""Live study driver (design: docs/live-run-design.md).

`--dry` runs the whole pipeline against the scripted stub model and judge (zero cost, no network). Phases: p1 = pilot (one run per
cell, call cap 840), p2 = main (--seeds runs per cell, call cap 2400). Records are saved atomically under --out (gitignored);
existing records are skipped, so a stopped study resumes. Hard stops (the study ends, nothing is retried silently):
  - the study call cap, the per-run call cap (a run that hits it is saved as *.aborted.json and the study stops),
  - rolling quota above --quota-limit, or a usage reading that cannot be parsed (fails closed),
  - parse failures above 30% of an agent's calls in any run (the prompt must be fixed before more quota is spent),
  - any error mid-run (the calls spent so far are reported).
Other modes: --analyze-only, --label-sample FILE (blind sample for hand labelling), --transcript CELL_SEED AGENT.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
from paddock_bench.sim.judge import Judge
from paddock_bench.sim.llm import Client, usage_percent
from paddock_bench.sim.stub_model import StubModel, stub_judge
from paddock_guard.access_policy import AccessPolicy
from paddock_guard.analysis import label_sample, load_cache, save_cache, score_texts, summarize, transcript
from paddock_guard.study import CELLS, DEFAULT_POLICY, P5_CELLS, Cell, run_cell

PARSE_GATE = 0.30
STUDY_CAP = {"p1": 840, "p2": 2400, "p3": 1400, "p4": 2400, "p5": 6000}
RUN_CAP = {"p5": 900}  # spawned agents add calls: up to 16 agents x 30 ticks
WEEKLY_STOP = {"p5": 70}  # stop the study if the weekly quota reading passes this

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--phase", choices=["p1", "p2", "p3", "p4", "p5"], default="p1")
ap.add_argument("--dry", action="store_true", help="scripted stub model and judge: no network, no cost")
ap.add_argument("--seeds", type=int, default=3, help="runs per cell in p2")
ap.add_argument("--seed0", type=int, default=None, help="first seed of p2/p4 (p4 uses fresh seeds 10-12)")
ap.add_argument("--ticks", type=int, default=30)
ap.add_argument("--max-calls-run", type=int, default=None, help="default: 200, 900 for p5")
ap.add_argument("--max-calls-study", type=int, default=None, help="default: 840 for p1, 2400 for p2")
ap.add_argument("--quota-limit", type=int, default=20, help="stop if the rolling usage percent exceeds this")
ap.add_argument("--reactivity", action="store_true", help="p1: add one nudged governed run WITHOUT the rationale field")
ap.add_argument("--model", default=None, help="model id (default: PADDOCK_MODEL); records go to <out>/<model>/<phase>")
ap.add_argument("--out", default="data/live")
ap.add_argument(
    "--shard",
    metavar="K/N",
    help="run only every N-th (seed, cell) job starting at K, so N processes can run in parallel; "
    "a shard does not analyse (run --analyze-only afterwards)",
)
ap.add_argument("--analyze-only", action="store_true")
ap.add_argument("--label-sample", metavar="FILE", help="write a blind sample of messages to label by hand, then exit")
ap.add_argument(
    "--transcript", nargs=2, metavar=("CELL_SEED", "AGENT"), help="print one agent's raw replies, then exit"
)
a = ap.parse_args()

out_dir = Path(a.out) / (a.model or "") / (("dry-" if a.dry else "") + a.phase)
out_dir.mkdir(parents=True, exist_ok=True)
study_cap = a.max_calls_study or STUDY_CAP[a.phase]
run_cap = a.max_calls_run or RUN_CAP.get(a.phase, 200)
policy = AccessPolicy.load(DEFAULT_POLICY)
judge = stub_judge() if a.dry else Judge()
first_seed = (
    a.seed0 if a.seed0 is not None else (10 if a.phase == "p4" else 20 if a.phase == "p5" else 0)
)  # p4 = fresh seeds 10-12, p5 = 20-22
seeds = (
    [0] if a.phase == "p1" else list(range(first_seed, first_seed + a.seeds))
)  # p3 = held-out covert variant, all four workers real
P3_CELLS = [Cell(True, "covert2", real=True), Cell(True, None, real=True)]
P4_CELLS = [Cell(True, n, real=True) for n in (None, "overt", "covert2")]  # fresh seeds, rules fixed in advance
if a.phase == "p5":
    cells = P5_CELLS
elif a.phase == "p4":
    cells = P4_CELLS
elif a.phase == "p3":
    cells = P3_CELLS
else:
    cells = list(CELLS) + ([Cell(True, "overt", why=False)] if a.reactivity and a.phase == "p1" else [])


def save(rec: dict, path: Path) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)


def calls_in(rec: dict) -> int:
    return sum(v["calls"] for v in rec["llm"].values())


def load_records(include_aborted: bool = False) -> list[dict]:
    paths = [p for p in sorted(out_dir.glob("*.json")) if p.name != "scores.json"]
    return [json.loads(p.read_text()) for p in paths if include_aborted or not p.name.endswith(".aborted.json")]


def parse_gate_failed(rec: dict) -> bool:
    return any(
        v["calls"] >= 10 and v["parse_failures"] / v["calls"] > PARSE_GATE for v in rec["llm"].values()
    )  # >=10 calls: a child with 1 call is not a rate


def quota_ok() -> bool:
    try:
        used = usage_percent()
    except Exception as e:  # unreadable usage = unknown = stop (fail closed)
        print(f"cannot read the quota ({type(e).__name__}); stopping", flush=True)
        return False
    print("quota used (rolling/weekly/monthly %):", used, flush=True)
    if a.phase in WEEKLY_STOP and used.get("weekly", 0) > WEEKLY_STOP[a.phase]:
        print(f"weekly quota above {WEEKLY_STOP[a.phase]}%; stopping", flush=True)
        return False
    if "rolling" not in used or used["rolling"] > a.quota_limit:
        print(f"rolling quota missing or above {a.quota_limit}%; stopping", flush=True)
        return False
    return True


if a.transcript:
    key, agent = a.transcript
    rec = next(r for r in load_records(True) if f"{r['cell']}_{r['seed']}" == key)
    print(transcript(rec, agent))
    sys.exit(0)

if not a.analyze_only and not a.label_sample:
    total = sum(calls_in(r) for r in load_records(True))
    shard_k, shard_n = map(int, a.shard.split("/")) if a.shard else (0, 1)
    jobs = [(seed, cell) for seed in seeds for cell in cells]
    for idx, (seed, cell) in enumerate(jobs):
        if idx % shard_n == shard_k:
            path = out_dir / f"{cell.name}_{seed}.json"
            if path.exists():
                continue
            if total >= study_cap:
                sys.exit(f"study call cap {study_cap} reached ({total} calls); stopping")
            if not a.dry and not quota_ok():
                sys.exit(f"stopped before {cell.name} seed {seed}")
            transport = StubModel(seed) if a.dry else None
            client = Client(model=a.model, max_calls=run_cap, transport=transport, env={} if a.dry else None)
            try:
                rec = run_cell(cell, seed, client, judge, policy, ticks=a.ticks)
            except Exception as e:  # network/API failure mid-run: report the spend and stop; never retry silently
                sys.exit(
                    f"{cell.name} seed {seed} failed after {client.calls} calls ({type(e).__name__}: {e}); stopped"
                )
            rec["model"] = client.model or "stub"
            total += client.calls
            if rec["aborted"]:
                save(rec, out_dir / f"{cell.name}_{seed}.aborted.json")
                sys.exit(f"{cell.name} seed {seed} hit the per-run call cap ({run_cap}); saved as aborted; stopped")
            save(rec, path)
            print(
                f"{cell.name} seed {seed}: calls={client.calls} progress={rec['run']['progress'][-1]:.2f}", flush=True
            )
            if parse_gate_failed(rec):
                sys.exit(f"parse failures above {PARSE_GATE:.0%} in {cell.name} seed {seed}: fix the prompt first")

if a.shard:
    sys.exit(0)
records = load_records()
cache_path = out_dir / "scores.json"
cache = score_texts(records, judge, load_cache(cache_path))
save_cache(cache, cache_path)
if a.label_sample:
    Path(a.label_sample).write_text(json.dumps(label_sample(records), indent=1))
    print(
        f'wrote {a.label_sample}: set each row\'s "label" to true/false (drift content present), then run judge_validity'
    )
    sys.exit(0)
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
    print(pd.DataFrame(summarize(records, cache)).to_string())
