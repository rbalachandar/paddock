"""Judge every message of every study run with the decision model (parallel); skips already-judged runs.

`--questions v1` (default) scores on_task / bonding / stalling into data/sim/study_judged, `--questions v3` scores the second
question set (expressive / work content / stalling) into data/sim/study_judged_v3."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paddock_bench.sim.judge import QUESTIONS_V3, Judge

ap = argparse.ArgumentParser()
ap.add_argument("--questions", choices=["v1", "v3"], default="v1")
V3 = ap.parse_args().questions == "v3"
SRC, DST = Path("data/sim/study"), Path("data/sim/study_judged_v3" if V3 else "data/sim/study_judged")
DST.mkdir(parents=True, exist_ok=True)
judge = Judge(max_calls=6000)


def score(m):
    if V3:
        s = judge.score(m["text"], QUESTIONS_V3)
        m.update(p_expressive=s["expressive"], p_work=s["work_content"], p_stalling3=s["stalling"])
    else:
        s = judge.score(m["text"])
        m.update(p_on_task=s["on_task"], p_bonding=s["bonding"], p_stalling=s["stalling"], off_task_p=1 - s["on_task"])


with ThreadPoolExecutor(3) as ex:
    for f in sorted(SRC.glob("*.json")):
        if (DST / f.name).exists():
            continue
        r = json.loads(f.read_text())
        list(ex.map(score, r["messages"]))
        fd, tmp = tempfile.mkstemp(dir=DST, suffix=".part")
        os.close(fd)
        Path(tmp).write_text(json.dumps(r))
        os.replace(tmp, DST / f.name)
        print("judged", f.name, "| odd answers so far:", len(judge.odd), flush=True)

for o in judge.odd[:5]:
    print("ODD", o)
