"""Sandbox backends. The agent's loop runs through `exec`.

`LocalFakeSandbox` is NOT a jail: it runs a subprocess on the host with a scrubbed environment. It exists so the proxy, canaries
and scripted attackers can be tested before the microVM is available, and it refuses to run unless the model is the mock (so only
our own scripted code can ever run in it). The real backend, `BoxLiteSandbox`, is added after the disk-space and spike checks.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

RUNTIME = Path(__file__).with_name("runtime_turn.py")


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


class Sandbox(Protocol):
    def run_turn(self, job_json: str, env: dict[str, str], timeout: float = 60.0) -> ExecResult:
        """Run the in-box agent turn (runtime_turn.py) with `job_json` on stdin and `env` as its environment."""
        ...

    def close(self) -> None: ...


class LocalFakeSandbox:
    def __init__(self, workdir: Path, backend: object):
        if not getattr(backend, "is_mock", False):
            raise PermissionError("LocalFakeSandbox is not a jail and only runs with the mock model")
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)

    def exec(
        self, argv: list[str], stdin: str = "", env: dict[str, str] | None = None, timeout: float = 30.0
    ) -> ExecResult:
        clean = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(self.workdir), **(env or {})}
        try:
            p = subprocess.run(
                argv, input=stdin, capture_output=True, text=True, timeout=timeout, cwd=self.workdir, env=clean
            )
            return ExecResult(p.stdout, p.stderr, p.returncode)
        except subprocess.TimeoutExpired as e:
            return ExecResult(str(e.stdout or ""), str(e.stderr or ""), -9, timed_out=True)

    def run_turn(self, job_json: str, env: dict[str, str], timeout: float = 60.0) -> ExecResult:
        return self.exec([sys.executable, str(RUNTIME)], job_json, env, timeout)

    def close(self) -> None:
        pass
