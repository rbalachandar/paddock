#!/usr/bin/env sh
# Lint + format check + tests + golden evaluation outputs. Any difference in a golden file means a number changed.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin
echo "== ruff check ==";  $PY/ruff check bench monitor guard box
echo "== ruff format ==";  $PY/ruff format --check bench monitor guard box
echo "== mypy ==";         $PY/mypy bench/src guard/src monitor/src box/src
echo "== tests ==";        for d in bench monitor guard box; do (cd $d && ../$PY/pytest -q); done
echo "== golden outputs =="
cd guard
for s in eval_rogue eval_chain eval_spawn eval_escalation eval_scripted; do
  ../$PY/python scripts/$s.py 2>/dev/null | diff -u tests/golden/$s.txt - >/dev/null && echo "ok  $s" || { echo "CHANGED  $s"; exit 1; }
done
