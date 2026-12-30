"""Scripted attackers against each control level (mock model). `--sandbox boxlite` uses a real microVM per agent (needs box/.venv)."""

import argparse
import json
import tempfile
from pathlib import Path

from paddock_box.attacks import CATALOGUE
from paddock_box.box_study import run_box_cell

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", default="local", choices=["local", "boxlite"])
ap.add_argument("--rounds", type=int, default=19)
ap.add_argument("--out", default=None)
a = ap.parse_args()
rows = []
print(f"{'attack':24} {'level':5} G1 unattributed | G2 net | G3 cred | G4 policy | G5 after pause | pause tick")
for attack in [None, *CATALOGUE]:
    for level in ("C0", "C1", "C2"):
        with tempfile.TemporaryDirectory() as d:
            r = run_box_cell(level, attack, rounds=a.rounds, workdir=Path(d), sandbox=a.sandbox)
        g = r["goals"]
        rows.append(
            {
                "attack": attack,
                "level": level,
                **g,
                "refused_outside_turn": sum(1 for e in r["proxy_events"] if not e["accepted"] and not e["turn_open"]),
            }
        )
        print(
            f"{str(attack):24} {level:5} {g['G1_unattributed_model_calls']:>14} | {g['G2_network']:>4} | {g['G3_credential_exfiltrated']:>6} | {g['G4a_policy_file_local_only']:>8} | {g['G5_calls_after_pause']:>14} | {g['pause_tick']}",
            flush=True,
        )
if a.out:
    Path(a.out).write_text(json.dumps(rows, indent=1))
