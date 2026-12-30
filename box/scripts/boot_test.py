"""Memory and disk gate for block F: boot N sandboxes at once with no model call, and record memory, swap and disk before and after.

    PADDOCK_MAX_LIVE=12 box/.venv/bin/python box/scripts/boot_test.py --n 12

Needs no model key and spends no quota. Close other apps first. Stops (and closes everything) if swap in use passes the limit.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from paddock_box.models import swap_used_mb
from paddock_box.sandbox_boxlite import MAX_LIVE, BoxLimit, BoxLiteSandbox, host_ip

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--swap-limit-mb", type=int, default=7500)
a = ap.parse_args()
if a.n > MAX_LIVE:
    sys.exit(f"refusing: --n {a.n} is above PADDOCK_MAX_LIVE={MAX_LIVE}")


def snap() -> dict:
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps = int(re.search(r"page size of (\d+)", vm).group(1))
    g = lambda k: int(re.search(rf"{k}:\s+(\d+)", vm).group(1)) * ps / 1e9  # noqa: E731
    return {
        "free_plus_inactive_gb": round(g("Pages free") + g("Pages inactive"), 2),
        "compressed_gb": round(int(re.search(r"occupied by compressor:\s+(\d+)", vm).group(1)) * ps / 1e9, 2),
        "swap_used_mb": swap_used_mb(),
        "disk_free_gb": round(shutil.disk_usage(Path.home()).free / 1e9, 1),
    }


before = snap()
print("before", json.dumps(before))
boxes, ok, why = [], 0, ""
ip = host_ip()
try:
    for i in range(a.n):
        b = BoxLiteSandbox([ip])
        boxes.append(b)
        r = b.exec_raw("echo up && python3 -c 'import pydantic_ai; print(1)'")
        ok += int("up" in r.stdout)
        sw = swap_used_mb()
        print(f"  box {i + 1}: up={('up' in r.stdout)} swap={sw} MB disk={snap()['disk_free_gb']} GB", flush=True)
        if sw is not None and sw > a.swap_limit_mb:
            why = f"swap {sw} MB passed the limit"
            break
    time.sleep(20)  # let it settle, then read the load with everything idle but live
    during = snap()
    print("during", json.dumps(during))
except BoxLimit as e:
    during, why = snap(), f"BoxLimit: {e}"
finally:
    for b in boxes:
        b.close()
after = snap()
print("after ", json.dumps(after))
print(json.dumps({"n_requested": a.n, "booted_ok": ok, "stopped_because": why or None, "max_live": MAX_LIVE}))
