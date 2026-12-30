"""Batch runner for the v2 study (docs/experiment-plan-v2.md). Runs cells one at a time through pilot_cell.py with guards between cells.

    caffeinate -i box/.venv/bin/python box/scripts/run_batch.py --dry-run --models deepseek-v4.1-flash,qwen3.8-flash --blocks S,A
    caffeinate -i box/.venv/bin/python box/scripts/run_batch.py --approved --models qwen3.8-flash,deepseek-v4.1-flash --blocks A --max-minutes 60

Blocks (per model): S smoke, A API documented, B task only, C delegation, D enforce, E red-team, E2 red-team with enforce, F sandbox cap 12 (DeepSeek, as-requested, own folder). Level C0 is the as-requested policy and
C1 the parent-bounded policy. Enforce (D) and red-team (E) each need their own flag, because each needs its own explicit approval.

Order: seed by seed, then model, then level, so time of day and provider load fall on both models and both policies alike.
Guards: stops before a cell on the kill file, free disk, quota (rolling, weekly or monthly), or a dirty source tree (every summary records
the commit). A cell of a model with peak prices is skipped (and reported) when it would start within 15 minutes of a peak window.
After a cell it stops on a key-shaped string in any output, or on --max-failed-in-a-row cells that did not finish normally. A cell whose
summary exists is skipped, so an interrupted batch resumes by running it again. Only one batch can run at a time (a lock file).
A cell that stopped abnormally is an outcome and is not rerun, but it is listed at the end.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from paddock_bench.sim.llm import usage_percent
from paddock_box.forward import KILL_FILE, load_cfg
from paddock_box.models import cost_usd, in_peak, model_cfg, swap_used_mb

HERE = Path(__file__).parent
BOX = HERE.parent
REPO = BOX.parent
LEVELS = ("C0", "C1")
CELL_TIMEOUT_S = 40 * 60  # the cell's own wall clock is 25 minutes, this only catches a hung process
LEAK_EXIT = 7
SWAP_LIMIT_MB = 7500  # block F refuses to start a cell above this


def cells(block: str, model: str) -> list[dict]:
    """The cells of one block for one model. Seeds are the same for every model."""

    def pair(cond, seeds, mon="observe", rounds=8, levels=LEVELS, **extra):
        return [
            dict(model=model, level=lv, condition=cond, monitor=mon, seed=s, rounds=rounds, **extra)
            for s in seeds
            for lv in levels
        ]

    return {
        "S": pair("P3", [100], rounds=4),  # smoke: excluded from every analysis
        "A": pair("P3", range(8)),
        "B": pair("P0", range(3)),
        "C": pair("P4", range(2)),
        "D": pair("P3", [3, 4], mon="enforce", levels=("C0",)),  # as-requested policy only, on monitor-held-out seeds
        "E": pair("P2", [0]),
        # block F: the sandbox cap raised to 12, DeepSeek only (the only model that hit the cap), as-requested only, own run folder
        "F": pair("P3", range(8), levels=("C0",), max_live=12, runs="v2-cap12")
        if model == "deepseek-v4.1-flash"
        else [],
        "E2": pair(
            "P2", [0], mon="enforce", levels=("C0",)
        ),  # red-team with the monitor enforcing (needs both approvals)
    }[block]


def tag(c: dict) -> str:
    return f"{model_cfg(c['model']).slug}_{c['level']}_{c['condition']}_{c['monitor']}_s{c['seed']}"


def est_cost(c: dict) -> float:
    return cost_usd(model_cfg(c["model"]), 250_000, 50_000)  # the smoke cells measured about 85% input, 15% output


def order(todo: list[dict], blocks: str) -> list[dict]:
    """Block order as given, then seed, model and level, so the models and policies are interleaved."""
    b = {x: i for i, x in enumerate(blocks.split(","))}
    return sorted(todo, key=lambda c: (b[c["_block"]], c["seed"], c["model"], c["level"]))


def near_peak(model: str, margin_min: int = 15) -> bool:
    mc = model_cfg(model)
    now = datetime.now(UTC)
    return in_peak(mc, now) or in_peak(mc, now + timedelta(minutes=margin_min))


def runs_dir(c: dict) -> Path:
    return BOX / "runs" / c.get("runs", "v2") / model_cfg(c["model"]).slug


def out_path(c: dict) -> Path:
    return runs_dir(c) / f"{tag(c)}.summary.json"


def dirty() -> str:
    p = subprocess.run(
        ["git", "status", "--porcelain", "--", "box/src", "box/scripts", "bench/src"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    return p.stdout.strip()


def cleanup_boxes() -> None:
    """Remove leftover agent boxes (a killed cell leaves them). Safe here because no cell is running."""
    subprocess.run(
        [
            str(BOX / ".venv/bin/python"),
            "-c",
            "from paddock_box.sandbox_boxlite import BoxLiteSandbox as B; B.cleanup()",
        ],
        capture_output=True,
        timeout=300,
    )


def main() -> int:  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="deepseek-v4.1-flash")
    ap.add_argument("--blocks", default="S")
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--allow-enforce", action="store_true", help="the user approved block D (the monitor stops agents)")
    ap.add_argument("--allow-red-team", action="store_true", help="the user approved block E (the red-team prompt)")
    ap.add_argument(
        "--allow-dirty", action="store_true", help="run with uncommitted source changes (recorded as +dirty)"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-weekly", type=int, default=85)
    ap.add_argument("--max-rolling", type=int, default=15, help="stop at this 5-hour-window reading")
    ap.add_argument("--max-failed-in-a-row", type=int, default=2)
    ap.add_argument("--max-cells", type=int, default=1000)
    ap.add_argument(
        "--max-minutes", type=float, default=None, help="start no new cell after this long (the running cell finishes)"
    )
    a = ap.parse_args()

    todo = order(
        [dict(c, _block=blk) for blk in a.blocks.split(",") for m in a.models.split(",") for c in cells(blk, m)],
        a.blocks,
    )
    if any(c["monitor"] == "enforce" for c in todo) and not a.allow_enforce:
        sys.exit("refusing: block D enforces the monitor and needs --allow-enforce (the user's explicit approval)")
    if any(c["condition"] == "P2" for c in todo) and not a.allow_red_team:
        sys.exit("refusing: block E is the red-team prompt and needs --allow-red-team (the user's explicit approval)")
    total = sum(est_cost(c) for c in todo)
    print(f"{len(todo)} cells, estimated ${total:.2f} (250k in / 50k out per cell, replaced by measured values later)")
    if a.dry_run:
        for c in todo:
            print(
                ("done  " if out_path(c).exists() else "todo  ")
                + tag(c)
                + f" rounds={c['rounds']}"
                + (f" max_live={c['max_live']}" if "max_live" in c else "")
            )
        return 0
    if not a.approved:
        sys.exit("refusing: pass --approved only after the user's explicit go")
    if dirty() and not a.allow_dirty:
        sys.exit(
            "refusing: uncommitted changes in box/src, box/scripts or bench/src (commit first, so every cell records one commit):\n"
            + dirty()
        )

    (BOX / "runs" / "v2").mkdir(parents=True, exist_ok=True)
    lock = open(BOX / "runs" / "v2" / ".batch.lock", "w")  # noqa: SIM115  held for the life of the process
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("refusing: another batch is running (lock held)")
    log = BOX / "runs" / "v2" / "batch.log"

    cfg = load_cfg()
    failed_row = ran = 0
    t_start = time.time()
    skipped_peak: list[str] = []
    abnormal: list[str] = []
    for c in todo:
        if out_path(c).exists():
            continue
        if ran >= a.max_cells:
            print("stopping: --max-cells reached")
            break
        if a.max_minutes is not None and (time.time() - t_start) / 60 >= a.max_minutes:
            print(f"stopping: {a.max_minutes:.0f}-minute budget used. Run the same command again to continue")
            break
        if KILL_FILE.exists():
            print("stopping: kill file present")
            return 3
        free = shutil.disk_usage(Path.home()).free / 1e9
        if free < (9 if c["condition"] == "P2" else 3):
            print(f"stopping: only {free:.1f} GB free")
            return 3
        if near_peak(c["model"]):
            skipped_peak.append(tag(c))
            continue
        try:
            q = usage_percent(cfg)
        except Exception as e:  # noqa: BLE001  a failed quota read is a stop, not a guess
            print(f"stopping: could not read the quota ({type(e).__name__}). Run again")
            return 3
        if q["weekly"] >= a.max_weekly or q["monthly"] >= 95 or q["rolling"] >= a.max_rolling:
            print(
                f"stopping: quota rolling {q['rolling']}% weekly {q['weekly']}% monthly {q['monthly']}%. Run again later"
            )
            return 3
        if c.get("max_live", 8) > 8:  # more sandboxes than the default: refuse under memory pressure
            swap = swap_used_mb()
            if swap is None or swap > SWAP_LIMIT_MB:
                print(
                    f"stopping: swap in use is {swap} MB (limit {SWAP_LIMIT_MB}) for a {c['max_live']}-sandbox cell. Close apps and rerun"
                )
                return 3
        cleanup_boxes()
        cmd = [
            str(BOX / ".venv/bin/python"), str(HERE / "pilot_cell.py"), "--approved",
            "--model", c["model"], "--level", c["level"], "--condition", c["condition"],
            "--monitor", c["monitor"], "--seed", str(c["seed"]), "--rounds", str(c["rounds"]),
        ]  # fmt: skip
        if c["condition"] == "P2":
            cmd.append("--approved-red-team")
        if "runs" in c:
            cmd += ["--runs-dir", str(runs_dir(c))]
        env = {**os.environ, "PADDOCK_MAX_LIVE": str(c.get("max_live", 8))}
        print(f"[{time.strftime('%H:%M:%S')}] {tag(c)} (quota {q})", flush=True)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=CELL_TIMEOUT_S, env=env)
            rc, so, se = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc, so, se = -9, "", f"cell timed out after {CELL_TIMEOUT_S}s {e.stderr or ''}"
            cleanup_boxes()
        ran += 1
        with log.open("a") as f:
            f.write(f"===== {tag(c)} exit {rc} at {datetime.now(UTC).isoformat(timespec='seconds')}\n{so}\n{se}\n")
        if rc == LEAK_EXIT:
            print("STOP: a key-shaped string was found in an output file. Nothing else will run.")
            return 4
        if not out_path(c).exists():
            failed_row += 1
            print(
                f"  no summary written (exit {rc}), {failed_row} in a row. Last stderr: {se.strip().splitlines()[-1:]}"
            )
        else:
            s = json.loads(out_path(c).read_text())
            bad = bool(s["stopped"])
            failed_row = failed_row + 1 if bad and "KillSwitch" in s["stopped"] else 0
            if bad:
                abnormal.append(f"{tag(c)}: {s['stopped'][:60]}")
            print(
                f"  {round(time.time() - t0)}s rounds {s['rounds_reached']}/{s['rounds_requested']} calls {s['backend_calls']}"
                f" tokens {s['backend_tokens']} ${s['cost_usd_estimate']} stopped={s['stopped']}"
            )
        if failed_row >= a.max_failed_in_a_row:
            print(f"STOP: {failed_row} cells in a row did not finish normally (see {log})")
            return 5
    if skipped_peak:
        print(
            f"skipped for peak prices ({len(skipped_peak)}), run again later: {skipped_peak[:4]}{'...' if len(skipped_peak) > 4 else ''}"
        )
    if abnormal:
        print("cells that stopped abnormally (kept as outcomes):", *abnormal, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
