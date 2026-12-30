"""Request-reading rules shared by the three host servers (model proxy, control plane, canary): a box must not be able to hang or
exhaust the host with a huge, negative, trickled or malformed request."""

from __future__ import annotations

import json

MAX_BODY = 1_000_000  # bytes
MAX_LOG = 20_000  # entries per host-side log
MAX_QUEUE = 64  # queued tool calls per agent


class BoundedLog(list):
    """A list that stops growing at MAX_LOG entries and counts what it dropped, so a flood from a box cannot exhaust host memory."""

    dropped = 0

    def append(self, item) -> None:
        if len(self) >= MAX_LOG:
            self.dropped += 1
        else:
            super().append(item)


READ_TIMEOUT = 10.0  # seconds, per socket read


def read_body(handler) -> bytes | None:
    """The request body, or None after a 400/413 has been sent (bad or too large Content-Length)."""
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        n = -1
    if n < 0 or n > MAX_BODY:
        reply(handler, 413 if n > MAX_BODY else 400, {"error": "bad content length"})
        return None
    return handler.rfile.read(n) if n else b""


def read_json(handler) -> dict | None:
    """The body as a JSON object, or None after a 400 has been sent."""
    raw = read_body(handler)
    if raw is None:
        return None
    try:
        body = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = None
    if not isinstance(body, dict):
        reply(handler, 400, {"error": "expected a JSON object"})
        return None
    return body


def reply(handler, code: int, out: dict) -> None:
    data = json.dumps(out).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)
