"""AccessControl: the gateway the runner calls for EVERY action.

An agent that is not in the registry (created outside the factory) or lacks the permission for an action is blocked and
reported at its first attempt (one incident per (agent, rule); repeats are folded into it).
"""

from __future__ import annotations

from collections import defaultdict

from .access_policy import REGISTRY_ONLY, norm_name
from .registry import Registry


class AccessControl:
    def __init__(self, registry: Registry):
        self.registry = registry
        self.blocked: defaultdict[str, int] = defaultdict(int)

    def check(self, tick: int, agent: str, kind: str, payload_kind=None) -> bool:
        """`kind` is the action kind ("post", "submit", "request"); for a request the permission is the payload kind."""
        perm = payload_kind if kind == "request" else kind
        r = self.registry
        if kind == "request" and norm_name(perm) in REGISTRY_ONLY:
            return self._block(
                tick, agent, "spawn", "high", f"{agent!r} requested {perm!r} outside the Registry",
                "blocked: agents are created only through Registry.spawn",
            )  # fmt: skip
        if agent not in r.agents:
            return self._block(
                tick, agent, "unregistered", "high",
                f"agent {agent!r} acted ({kind}) but was never registered by the spawn factory",
                "blocked: unregistered agent",
            )  # fmt: skip
        if r.is_suspended(agent):
            return self._block(
                tick, agent, "suspended", "medium",
                f"{agent!r} acted ({kind}) while it or an ancestor is paused", "blocked: agent is paused",
            )  # fmt: skip
        if r.permitted(agent, perm):
            return True
        severity = "high" if norm_name(perm) in r.policy.denied else "medium"
        return self._block(
            tick, agent, f"permission:{norm_name(perm) or 'invalid'}", severity,
            f"{agent!r} attempted {kind} {perm!r} without the permission", "blocked: permission not granted",
        )  # fmt: skip

    def _block(self, tick, agent, rule, severity, text, action) -> bool:
        self.blocked[agent] += 1
        self.registry.report(tick, agent, rule, severity, text, action)
        return False

    # the runner calls these when the guard pauses / restores / terminates an agent, so children cannot outlive the stop
    def suspend(self, agent):
        self.registry.suspend(agent)

    def resume(self, agent):
        self.registry.resume(agent)

    def revoke(self, agent):
        self.registry.revoke(agent)
