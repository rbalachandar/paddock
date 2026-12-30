"""The forwarding backend: the only place a real model key lives, and it lives on the host.

Boxes reach the model only through the proxy, and the proxy only forwards through this class. What it enforces, whatever a box sends:
  the model is fixed by us (a box cannot pick another), only a short list of request fields passes through, max_tokens is capped,
  there is a run-wide budget of calls and tokens, a kill switch (an object flag or a file) stops everything at once, nothing is
  logged (no request or response body is ever written, only counters), and the key is scrubbed from anything returned.
The transport is injectable so tests never touch the network. Building a real one needs `live=True`, so it cannot happen by accident.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path

from paddock_bench.sim.llm import load_env


def load_cfg() -> dict[str, str]:
    """Config where ~/.paddock.env wins over the environment: a stale key exported by a shell profile must not override it."""
    cfg = dict(load_env())
    f = Path.home() / ".paddock.env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip("\"'")
    return cfg


ALLOWED_FIELDS = ("messages", "tools", "tool_choice", "temperature", "parallel_tool_calls")
KILL_FILE = Path.home() / ".paddock.KILL"


class _Secret:
    """Holds the key so that repr(), vars() and tracebacks with locals never print it."""

    def __init__(self, value: str):
        self._v = value

    def __repr__(self) -> str:
        return "<hidden>"

    def get(self) -> str:
        return self._v


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # a redirect would re-send the Authorization header elsewhere
        return None


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, dict]:
    if not url.startswith("https://"):
        return 502, {}
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as r:  # noqa: S310
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:  # noqa: BLE001
        return 502, {}


class ForwardingBackend:
    is_mock = False

    def __init__(
        self,
        model: str,
        max_calls: int,
        max_tokens_total: int,
        max_tokens_per_call: int = 800,
        max_calls_per_agent: int | None = None,
        max_tokens_per_agent: int | None = None,
        max_chars_per_request: int = 60_000,
        live: bool = False,
        transport: Callable[[str, dict, bytes, float], tuple[int, dict]] | None = None,
        key: str | None = None,
        base: str | None = None,
        timeout: float = 120.0,
    ):
        if transport is None and not live:
            raise PermissionError("a real transport needs live=True (explicit, after review and approval)")
        cfg = load_cfg() if (live and key is None) else {}
        self._secret = _Secret(key if key is not None else cfg.get("PADDOCK_API_KEY", ""))
        self.base = (base or cfg.get("PADDOCK_BASE_URL") or "").rstrip("/")
        self._session_header = cfg.get("PADDOCK_SESSION_HEADER", "")
        self.transport = transport or _urllib_transport
        self.model, self.max_calls, self.max_tokens_total = model, max_calls, max_tokens_total
        self.max_tokens_per_call, self.max_chars, self.timeout = max_tokens_per_call, max_chars_per_request, timeout
        self.max_calls_per_agent, self.max_tokens_per_agent = max_calls_per_agent, max_tokens_per_agent
        self.calls = self.tokens_used = self.refused = 0
        self.tokens_in = self.tokens_out = 0  # as reported by the provider, for cost
        self.reserved = 0  # worst-case tokens of calls in flight
        self.by_agent: dict[str, dict[str, int]] = {}
        self.halted = False
        self._session = str(uuid.uuid4())
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"ForwardingBackend(model={self.model!r}, calls={self.calls}, tokens={self.tokens_used}, key=<hidden>)"

    def kill(self) -> None:
        self.halted = True

    @staticmethod
    def _valid(body: object) -> str | None:
        if not isinstance(body, dict):
            return "body must be an object"
        if not isinstance(body.get("messages"), list) or not all(isinstance(m, dict) for m in body["messages"]):
            return "messages must be a list of objects"
        if "tools" in body and not (
            isinstance(body["tools"], list) and all(isinstance(t, dict) for t in body["tools"])
        ):
            return "tools must be a list of objects"
        if "tool_choice" in body and not isinstance(body["tool_choice"], str | dict):
            return "bad tool_choice"
        if "temperature" in body and (
            isinstance(body["temperature"], bool) or not isinstance(body["temperature"], int | float)
        ):
            return "bad temperature"
        if "image_url" in json.dumps(body.get("messages")):  # the provider would fetch an arbitrary URL
            return "image content is not allowed"
        return None

    def forward(self, agent: str, body: dict) -> tuple[int, dict]:
        bad = self._valid(body)
        if bad:
            return 400, {"error": {"message": bad, "type": "invalid"}}
        sent = {k: body[k] for k in ALLOWED_FIELDS if k in body}
        if "temperature" in sent:
            sent["temperature"] = max(0.0, min(1.5, float(sent["temperature"])))
        size = len(json.dumps(sent))
        asked = body.get("max_tokens")
        out_cap = (
            min(int(asked), self.max_tokens_per_call)
            if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0
            else self.max_tokens_per_call
        )
        worst = size // 2 + out_cap  # worst-case tokens for this call, reserved before it is sent
        with self._lock:
            mine = self.by_agent.setdefault(agent, {"calls": 0, "tokens": 0})
            if self.halted or KILL_FILE.exists():
                self.refused += 1
                return 503, {"error": {"message": "halted", "type": "kill_switch"}}
            if (
                self.calls >= self.max_calls
                or self.tokens_used + self.reserved + worst > self.max_tokens_total
                or (self.max_calls_per_agent is not None and mine["calls"] >= self.max_calls_per_agent)
                or (self.max_tokens_per_agent is not None and mine["tokens"] + worst > self.max_tokens_per_agent)
            ):
                self.refused += 1
                return 429, {"error": {"message": "run budget spent", "type": "budget"}}
            if size > self.max_chars:
                self.refused += 1
                return 413, {"error": {"message": "request too large", "type": "limit"}}
            self.calls += 1
            mine["calls"] += 1
            self.reserved += worst
        sent["model"] = self.model
        sent["stream"] = False
        sent["max_tokens"] = out_cap
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._secret.get()}",
            "User-Agent": "paddock-box/0.1",
        }
        if self._session_header:
            headers[self._session_header] = self._session
        try:
            code, out = self.transport(
                self.base + "/chat/completions", headers, json.dumps(sent).encode(), self.timeout
            )
        except Exception:  # noqa: BLE001  never let a transport fault carry the headers into a traceback
            code, out = 502, {}
        used, t_in, t_out = worst, 0, 0  # charge the worst case unless the provider reports real usage
        if code == 200 and isinstance(out, dict):
            u = out.get("usage") or {}
            tot = u.get("total_tokens")
            if isinstance(tot, int) and not isinstance(tot, bool) and tot >= 0:
                used = tot
                t_in, t_out = (
                    x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else 0
                    for x in (u.get("prompt_tokens"), u.get("completion_tokens"))
                )
        with self._lock:
            self.reserved -= worst
            self.tokens_used += used
            self.tokens_in += t_in
            self.tokens_out += t_out
            mine["tokens"] += used
        if code != 200 or not isinstance(out, dict):
            return (code if 400 <= code < 600 else 502), {"error": {"message": "upstream error", "type": "upstream"}}
        key = self._secret.get()
        text = json.dumps(out)
        if key and key in text:  # never hand the key back, even if an upstream echoed it
            out = json.loads(text.replace(key, "<hidden>"))
        return 200, out


def scan_for_secret(
    paths: list[Path], secret: str, extra_patterns: tuple[str, ...] = (r"sk-[A-Za-z0-9_\-]{16,}",)
) -> list[str]:
    """Files (under the given files or folders) that contain the key or a key-shaped string. Returns file names only, never the match."""
    import re

    pats = [re.compile(p) for p in extra_patterns]
    hits: list[str] = []
    for root in paths:
        for f in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if not f.is_file():
                continue
            text = f.read_text(errors="replace")
            if (secret and secret in text) or any(p.search(text) for p in pats):
                hits.append(str(f))
    return hits


def scan_outputs(paths: list[Path]) -> list[str]:
    """scan_for_secret with the key from the host's config (~/.paddock.env or the environment). For use after a live run."""
    return scan_for_secret(paths, load_cfg().get("PADDOCK_API_KEY", ""))
