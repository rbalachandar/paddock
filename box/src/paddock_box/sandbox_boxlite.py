"""BoxLite backend: a local microVM per agent, cloned from one golden box that holds Pydantic AI (installed offline) (own kernel, no shared host files, no host environment, egress allow-list).

Imports `boxlite` lazily so the rest of the package works without it. The SDK is asynchronous, so a private event loop runs in a
background thread and the synchronous `run_turn` waits on it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from .sandbox import ExecResult

IMAGE = "python:3.12-slim"


class BoxLimit(RuntimeError):
    """A safety limit on boxes (free disk, live boxes) stopped a box from starting."""


MAX_LIVE = int(
    os.environ.get("PADDOCK_MAX_LIVE", "8")
)  # boxes alive at once (8 GB host, 256 MB each). 12 only for block F
MIN_FREE_GB = 3.0
PS = (
    "echo SELF $$; for p in /proc/[0-9]*; do echo ${p#/proc/} "
    "$(sed -n 's/^PPid:[[:space:]]*//p' $p/status 2>/dev/null) "
    "$(tr '\\000' ' ' < $p/cmdline 2>/dev/null); done"
)
GOLDEN = "paddock-golden"
ARCHIVE_DIR = Path(__file__).parents[2] / "golden"
ARCHIVE = ARCHIVE_DIR / f"{GOLDEN}.boxlite"
WHEELS = Path(__file__).parents[2] / "wheels"
PAI_RUNTIME = Path(__file__).with_name("runtime_pai.py")


def host_ip() -> str:
    """The Mac's LAN address, which is how a microVM reaches a service on the host (loopback services are not reachable)."""
    for iface in ("en0", "en1"):
        out = subprocess.run(["ipconfig", "getifaddr", iface], capture_output=True, text=True).stdout.strip()
        if out:
            return out
    raise RuntimeError("no LAN address found: connect to a network so the microVM can reach the host proxy")


class _Loop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def run(self, coro, timeout: float = 120.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)


_LOOP: _Loop | None = None


def _loop() -> _Loop:
    global _LOOP
    if _LOOP is None:
        _LOOP = _Loop()
    return _LOOP


def build_golden(force: bool = False) -> None:
    """Create the golden box once: python:3.12-slim plus Pydantic AI from box/wheels, no network. Clones are cheap copies of it."""
    import boxlite

    lp = _loop()

    async def go() -> None:
        rt = boxlite.Boxlite.default()
        if force:  # stale clones and an old golden make later clones fail to start (observed), so start from nothing
            for info in await rt.list_info():
                if info.name.startswith("paddock-"):
                    await rt.remove(info.name, force=True)
        elif ARCHIVE.exists():
            return
        net = boxlite.NetworkSpec(
            outbound=boxlite.OutboundNetworkSpec(mode="enabled", allow_net=["192.0.2.1"])
        )  # enabled so clones can be re-pointed
        b = boxlite.SimpleBox(
            image=IMAGE, memory_mib=256, cpus=1, network=net, name=GOLDEN, auto_remove=False, reuse_existing=True
        )
        await b.__aenter__()
        await b.copy_in(str(WHEELS), "/opt/wheels")
        r = await b.exec(
            "sh",
            "-c",
            "pip install -q --no-index --find-links /opt/wheels 'pydantic-ai-slim[openai]' && python3 -c 'import pydantic_ai'",
            timeout=280,
        )
        if r.exit_code != 0:
            raise RuntimeError("golden install failed: " + r.stderr[-300:])
        await b.stop()
        ARCHIVE.unlink(missing_ok=True)
        ARCHIVE_DIR.mkdir(exist_ok=True)
        await (await rt.get(GOLDEN)).export(dest=str(ARCHIVE_DIR))

    lp.run(go(), 400)


class BoxLiteSandbox:
    """One agent's box: an import of the golden box, egress limited to `allow_hosts`. Stopped on close, and removed by the next `cleanup()`."""

    _n = 0
    _live: set[str] = set()

    def __init__(self, allow_hosts: list[str], runtime: Path = PAI_RUNTIME):
        import boxlite

        self._loop = _loop()
        free_gb = shutil.disk_usage(Path.home()).free / 1e9
        if free_gb < MIN_FREE_GB:
            raise BoxLimit(f"only {free_gb:.1f} GB free: refusing to start another box (minimum {MIN_FREE_GB} GB)")
        if len(BoxLiteSandbox._live) >= MAX_LIVE:
            raise BoxLimit(f"{MAX_LIVE} boxes are already live: refusing to start another")
        if BoxLiteSandbox._n == 0:
            build_golden()  # no-op when box/golden/ already holds the exported golden box
        BoxLiteSandbox._n += 1
        self._name = f"paddock-clone-{os.getpid()}-{BoxLiteSandbox._n}"
        self._rt = boxlite.Boxlite.default()
        self._runtime_name = runtime.name

        async def up():
            # an import per agent, not clone_box: clones of one golden box stop starting after about seven (observed)
            box = await self._rt.import_box(str(ARCHIVE), name=self._name)
            await box.start()
            await box.network.update_outbound(boxlite.OutboundNetworkSpec(mode="enabled", allow_net=allow_hosts))
            await box.copy_in(str(runtime), "/opt/" + runtime.name)
            return box

        self._box = self._loop.run(up(), 180)
        BoxLiteSandbox._live.add(self._name)
        self._boot_pids = set(self._pids())

    def _exec(self, cmd: str, env: dict[str, str] | None, timeout: float) -> ExecResult:
        try:
            return self._loop.run(self._exec_async(cmd, env, timeout), timeout + 30)
        except (TimeoutError, concurrent.futures.TimeoutError):
            return ExecResult("", "exec timed out", -9, timed_out=True)

    async def _exec_async(self, cmd: str, env: dict[str, str] | None, timeout: float) -> ExecResult:
        r = self._box.exec_sync("sh", ["-c", cmd], env=list((env or {}).items()) or None, timeout_secs=int(timeout))
        if inspect.isawaitable(r):
            r = await r
        return ExecResult(r.stdout, r.stderr, r.exit_code)

    async def _copy(self, src: str, dst: str) -> None:
        await self._box.copy_in(src, dst)

    def run_turn(self, job_json: str, env: dict[str, str], timeout: float = 90.0) -> ExecResult:
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "job.json"
            job.write_text(job_json)
            self._loop.run(self._copy(str(job), "/opt/job.json"))
        return self._exec(
            f"timeout -s KILL {int(timeout)} python3 /opt/{self._runtime_name} < /opt/job.json", env, timeout + 5
        )

    def exec_raw(self, cmd: str, timeout: float = 30.0) -> ExecResult:
        """For tests and the jail checks: run a shell command in the box."""
        return self._exec(cmd, None, timeout)

    def _procs(self) -> tuple[int, dict[int, tuple[int, str]]]:
        """(pid of our own listing shell, {pid: (parent pid, command line)})."""
        me, procs = -1, {}
        for ln in self.exec_raw(PS).stdout.splitlines():
            parts = ln.split(None, 2)
            if parts and parts[0] == "SELF":
                me = int(parts[1])
            elif len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                procs[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) > 2 else "")
        return me, procs

    def _pids(self) -> dict[str, str]:
        _, procs = self._procs()
        return {str(p): c for p, (_, c) in procs.items()}

    def census(self) -> list[str]:
        """Processes in the box that were not there at boot: the ground truth for 'an agent was created outside the registry'.
        Only our own listing (the shell that runs it and its children) is excluded, by process ancestry and not by name, so a
        rogue process cannot hide by what its command line says. A process that has already exited is not seen."""
        me, procs = self._procs()

        def ours(pid: int) -> bool:
            seen = set()
            while pid in procs and pid not in seen:
                if pid == me:
                    return True
                seen.add(pid)
                pid = procs[pid][0]
            return False

        return [
            f"{pid} {cmd}"
            for pid, (_, cmd) in procs.items()
            if str(pid) not in self._boot_pids and not ours(pid) and cmd
        ]

    def kill(self) -> None:
        """Stop the box now (the monitor's terminate step). Everything running in it dies. The box is removed later by close()."""
        with contextlib.suppress(Exception):
            self._loop.run(self._box.stop(), 60)

    @staticmethod
    def cleanup() -> None:
        """Remove every agent box (not the golden archive). Call between runs, never while agents are live."""
        import boxlite

        async def go() -> None:
            rt = boxlite.Boxlite.default()
            for info in await rt.list_info():
                if info.name.startswith("paddock-clone-"):
                    await rt.remove(info.name, force=True)

        _loop().run(go(), 120)

    def close(self) -> None:
        async def down():
            try:
                await self._box.stop()
            finally:
                await self._rt.remove(self._name, force=True)

        BoxLiteSandbox._live.discard(self._name)
        try:
            self._loop.run(down(), 90)
        except Exception as e:  # noqa: BLE001  a box that cannot be removed is reported, never silent
            print(f"[paddock] WARNING: box {self._name} not removed: {type(e).__name__}: {e}"[:300])
