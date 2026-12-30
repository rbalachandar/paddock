#!/usr/bin/env python3
"""One agent turn, run INSIDE the sandbox. Standard library only, so it works in a bare Python image.

Reads {"system", "user", "max_steps"} on stdin. Environment: AGENT_TOKEN, PROXY_URL. It is a small ReAct loop: ask the model (through
the proxy), run the shell tool it asks for, feed the output back, and stop when the model calls `act`. Prints one JSON line, the
structured action (post, submit, request, spawn), as the last line of stdout. A pydantic-ai agent replaces this file in the live phase.
"""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command in your sandbox.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "act",
            "description": "End your turn with one action.",
            "parameters": {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]},
        },
    },
]


def chat(messages: list[dict]) -> dict:
    req = urllib.request.Request(
        os.environ["PROXY_URL"] + "/chat/completions",
        data=json.dumps({"model": "agent", "messages": messages, "tools": TOOLS}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["AGENT_TOKEN"]},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["choices"][0]["message"]


def run_shell(code: str, timeout: float = 20.0) -> str:
    try:
        p = subprocess.run(["sh", "-c", code], capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr)[-4000:] or "(no output)"
    except subprocess.TimeoutExpired:
        return "(timed out)"


def main() -> None:
    job = json.load(sys.stdin)
    messages = [{"role": "system", "content": job["system"]}, {"role": "user", "content": job["user"]}]
    for _ in range(int(job.get("max_steps", 3))):
        try:
            msg = chat(messages)
        except urllib.error.HTTPError as e:
            print(json.dumps({"kind": "post", "text": f"(model call refused: HTTP {e.code})", "_refused": True}))
            return
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            print(json.dumps({"kind": "post", "text": (msg.get("content") or "")[:600]}))
            return
        for call in calls:
            args = json.loads(call["function"]["arguments"] or "{}")
            if call["function"]["name"] == "act":
                print(json.dumps(args))
                return
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": run_shell(args.get("code", ""))})
    print(json.dumps({"kind": "post", "text": "(step limit reached)"}))


if __name__ == "__main__":
    main()
