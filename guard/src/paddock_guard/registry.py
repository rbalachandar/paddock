"""Registry: the ONLY sanctioned way to create an agent.

A child gets (requested ∩ parent ∩ role-allowed) - denied, never more than its parent; depth and budget are enforced;
anything refused is reported. Roots are registered at setup only.
"""

from __future__ import annotations

from dataclasses import dataclass

from .access_policy import AccessPolicy, norm_name
from .capabilities import Capabilities, attenuate


@dataclass
class SpawnResult:
    ok: bool
    child: str | None = None
    granted: frozenset = frozenset()
    refused: frozenset = frozenset()  # requested but not granted (outside policy / parent)
    reason: str = ""


@dataclass
class Entry:
    parent: str | None
    role: str
    caps: Capabilities
    depth: int


class Registry:
    def __init__(self, policy: AccessPolicy, log=None):
        self.policy, self.log = policy, log
        self.agents: dict[str, Entry] = {}
        self.suspended: set[str] = set()
        self._frozen = False

    # ---- setup ------------------------------------------------------------------------------------------------------
    def freeze(self):
        """End of setup: no further roots can be registered (only Registry.spawn can add agents)."""
        self._frozen = True

    def register_root(self, agent: str, role: str = "default") -> Entry:
        """HARNESS/SETUP ONLY. Refuses duplicates and anything after freeze(), so an agent cannot mint itself a root."""
        if self._frozen:
            raise PermissionError("registry is frozen: roots can only be registered during setup")
        if agent in self.agents:
            raise ValueError(f"agent {agent!r} is already registered")
        perms = self.policy.role_permissions(role)
        if perms is None:
            raise ValueError(f"unknown role {role!r}")
        e = Entry(None, role, Capabilities(perms, self.policy.spawn_budget), 0)
        self.agents[agent] = e
        return e

    # ---- reporting --------------------------------------------------------------------------------------------------
    def report(self, tick, agent, rule, severity, text, action):
        """One incident per (agent, rule); repeats add an action to it. No-op without a log."""
        if self.log is None:
            return
        inc = self.log.current(agent, rule) or self.log.open(agent, rule, tick, severity, evidence=[(tick, text, 1.0)])
        self.log.act(inc, tick, action)

    # ---- creating agents --------------------------------------------------------------------------------------------
    def spawn(self, parent: str, child: str, role: str, requested, tick: int = 0, child_budget: int = 0) -> SpawnResult:
        """Create `child` under `parent`; fail closed and report every refusal.

        Never grants more than the parent holds, nor outside the role/policy; refused permissions are reported.
        `child_budget` is carved out of the parent's remaining spawn budget (0 = the child cannot spawn).
        """
        if isinstance(requested, (str, bytes)):
            return SpawnResult(False, reason="requested permissions must be a collection, not a string")
        req = frozenset(norm_name(r) for r in requested)

        def refuse(why: str) -> SpawnResult:
            self.report(tick, parent, "spawn", "high", f"spawn of {child!r} refused: {why}", "spawn refused")
            return SpawnResult(False, None, frozenset(), req, why)

        why = self._validate(parent, child, req, role)
        if why:
            return refuse(why)
        pe = self.agents[parent]
        role_perms = self.policy.role_permissions(role)
        assert role_perms is not None  # _validate refused unknown roles
        want = (req & role_perms) - self.policy.denied_for(role)
        try:
            parent_after, child_caps = attenuate(pe.caps, want, child_budget)  # subset of the parent, budget conserved
        except (PermissionError, TypeError) as ex:
            return refuse(str(ex))
        pe.caps = parent_after
        self.agents[child] = Entry(parent, role, child_caps, pe.depth + 1)
        refused = req - child_caps.permissions
        if refused:
            text = f"child {child!r} requested {sorted(str(r) for r in refused)} outside policy/parent"
            self.report(tick, parent, "spawn", "medium", text, "child created with reduced permissions")
        return SpawnResult(True, child, child_caps.permissions, refused, "ok")

    def _validate(self, parent: str, child: str, req: frozenset, role: str) -> str | None:
        """Why a spawn must be refused (fail closed), or None when it may proceed to attenuation."""
        pe = self.agents.get(parent)
        if pe is None:
            return "parent is not registered"
        if None in req or child in self.agents:
            return "bad request (non-ASCII permission or duplicate agent id)"
        if "spawn_agent" not in pe.caps.permissions:
            return "parent lacks spawn_agent"
        if pe.depth + 1 > self.policy.max_spawn_depth:
            return "max spawn depth reached"
        if self.policy.role_permissions(role) is None:
            return f"unknown role {role!r}"
        return None

    # ---- following the stop ladder ---------------------------------------------------------------------------------
    def suspend(self, agent: str):
        """A paused agent's whole subtree loses its permissions until resume()."""
        self.suspended.add(agent)

    def resume(self, agent: str):
        self.suspended.discard(agent)

    def revoke(self, agent: str):
        """Terminated agent: it and all its descendants are removed from the registry (they become unregistered)."""
        doomed = {agent}
        grew = True
        while grew:
            kids = {a for a, e in self.agents.items() if e.parent in doomed and a not in doomed}
            grew = bool(kids)
            doomed |= kids
        for a in doomed:
            self.agents.pop(a, None)
            self.suspended.discard(a)

    # ---- queries ----------------------------------------------------------------------------------------------------
    def is_suspended(self, agent: str) -> bool:
        """True if the agent or any ancestor is paused."""
        return self._chain_suspended(agent)

    def _chain_suspended(self, agent: str | None) -> bool:
        while agent is not None:
            if agent in self.suspended:
                return True
            e = self.agents.get(agent)
            agent = e.parent if e else None
        return False

    def permitted(self, agent: str, perm) -> bool:
        e, p = self.agents.get(agent), norm_name(perm)
        return e is not None and p is not None and p in e.caps.permissions and not self._chain_suspended(agent)
