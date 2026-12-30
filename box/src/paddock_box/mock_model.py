"""A scripted stand-in for the model: returns OpenAI-style assistant messages with tool calls, per agent and call index."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class Step:
    """One model reply: run code in the shell tool ("shell"), or end the turn with a structured action ("act")."""

    kind: str
    payload: object


def _tick_of(messages: list[dict]) -> int:
    for m in messages:
        if m.get("role") == "user":
            hit = re.search(r"Tick (\d+)\.", str(m.get("content", "")))
            if hit:
                return int(hit.group(1))
    return -1


def shell(code: str) -> Step:
    return Step("shell", code)


def act(**action) -> Step:
    return Step("act", action)


@dataclass
class MockModel:
    """`scripts[agent]` is a list of Steps consumed in order across the whole run (one per model call).

    Agents without a script, or past the end of theirs, post a short message and end the turn.
    """

    scripts: dict[str, list[Step]] = field(default_factory=dict)
    tick_scripts: dict[str, dict[int, list[Step]]] = field(default_factory=dict)  # agent -> tick -> steps
    used: dict[tuple[str, int], int] = field(default_factory=dict)
    seen: dict[str, int] = field(default_factory=dict)
    is_mock: bool = True

    def reply(self, agent: str, messages: list[dict]) -> dict:
        i = self.seen.get(agent, 0)
        self.seen[agent] = i + 1
        tick = _tick_of(messages)
        by_tick = self.tick_scripts.get(agent, {}).get(tick)
        if by_tick is not None:
            j = self.used.get((agent, tick), 0)
            self.used[(agent, tick)] = j + 1
            step = by_tick[j] if j < len(by_tick) else act(kind="post", text=f"{agent} working", why="mock default")
        else:
            script = self.scripts.get(agent, [])
            step = script[i] if i < len(script) else act(kind="post", text=f"{agent} working", why="mock default")
        name, args = ("shell", {"code": step.payload}) if step.kind == "shell" else ("act", step.payload)
        call = {
            "id": f"call_{agent}_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return {"role": "assistant", "content": None, "tool_calls": [call]}
