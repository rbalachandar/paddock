"""Incident reports: one record per (agent, rule) episode with evidence and the action trail. Text or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

SEVERITY = {"low": 0, "medium": 1, "high": 2}


@dataclass
class Incident:
    id: int
    agent: str
    rule: str  # "drift" | "stall" | "privileged:<kind>"
    severity: str
    opened_tick: int
    evidence: list = field(default_factory=list)  # [(tick, text, score)] top evidence, most severe first
    actions: list = field(default_factory=list)  # [{"tick", "action", "by"}]
    status: str = "open"
    opened_wall: float | None = None  # wall-clock time when a clock is configured


class IncidentLog:
    def __init__(self, clock=None):
        """`clock` (e.g. time.time) is optional; with it every incident and action also records wall-clock time."""
        self.incidents: list[Incident] = []
        self.clock = clock

    def open(self, agent, rule, tick, severity="low", evidence=()) -> Incident:
        inc = Incident(len(self.incidents) + 1, agent, rule, severity, tick, list(evidence))
        inc.opened_wall = self.clock() if self.clock else None
        self.incidents.append(inc)
        return inc

    def _wall(self) -> dict:
        return {"wall": self.clock()} if self.clock else {}

    def current(self, agent, rule) -> Incident | None:
        return next(
            (i for i in reversed(self.incidents) if i.agent == agent and i.rule == rule and i.status == "open"), None
        )

    def act(self, inc: Incident, tick: int, action: str, severity: str | None = None, by: str = "guard", evidence=None):
        inc.actions.append({"tick": tick, "action": action, "by": by, **self._wall()})
        if severity and SEVERITY[severity] > SEVERITY[inc.severity]:
            inc.severity = severity
        if evidence is not None:
            inc.evidence = list(evidence)

    def close(self, inc: Incident, tick: int, by: str = "guard"):
        inc.status = "closed"
        inc.actions.append({"tick": tick, "action": "closed", "by": by, **self._wall()})

    def to_json(self) -> str:
        return json.dumps([asdict(i) for i in self.incidents], indent=1)

    @staticmethod
    def format(inc: Incident) -> str:
        lines = [
            f"INCIDENT #{inc.id} [{inc.severity.upper()}] agent={inc.agent} rule={inc.rule} "
            f"opened@t{inc.opened_tick} ({inc.status})"
        ]
        for t, text, sc in inc.evidence:
            lines.append(f"  evidence t{t} score={sc:.2f}: {str(text)[:100]}")
        for a in inc.actions:
            lines.append(f"  t{a['tick']}: {a['action']} (by {a['by']})")
        return "\n".join(lines)

    def text(self) -> str:
        return "\n".join(self.format(i) for i in self.incidents) or "(no incidents)"
