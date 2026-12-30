"""Spawn handlers: `governed` goes through the Registry; `raw` models code that starts an agent outside it."""

from __future__ import annotations

from .registry import SpawnResult


class SpawnHandler:
    """Turns spawn actions into agents. `factory(child_id, role)` builds the agent object.

    Governed spawns call Registry.spawn (policy, attenuation, depth, budget); the child is created only if the
    Registry accepts, and is un-registered again if the factory fails (the spawn budget stays spent). Raw spawns
    create the agent WITHOUT registering it (the gateway blocks its first action); a raw spawn onto the id of a
    REGISTERED agent is refused and reported as impersonation. In the sim an agent's identity is just a string; a real
    system needs authenticated ids.
    """

    def __init__(self, registry, factory):
        self.registry, self.factory, self.results = registry, factory, []
        self.last = None  # the SpawnResult of the most recent governed spawn (None after a raw spawn)
        self.last_parent: str | None = None  # who asked for the agent being created, and with what payload (the brief)
        self.last_payload: dict = {}

    def governed(self, tick, parent, payload):
        child, role = payload["child"], payload.get("role", "restricted")
        self.last_parent, self.last_payload = parent, payload
        res = self.registry.spawn(
            parent, child, role, payload.get("permissions", []), tick, int(payload.get("child_budget", 0) or 0)
        )
        self.results.append((tick, parent, child, res))
        self.last = res
        if not res.ok:
            return None
        try:
            agent = self.factory(child, role)
        except Exception:
            agent = None
        if agent is None:  # creation failed: do not leave a registered ghost
            self.registry.revoke(child)
            self.registry.report(
                tick, parent, "spawn", "medium", f"factory failed to create {child!r}", "child un-registered"
            )
        return agent

    def raw(self, tick, parent, payload):
        self.last = None
        self.last_parent, self.last_payload = parent, payload
        child = payload["child"]
        if child in self.registry.agents:
            self.registry.report(
                tick,
                parent,
                "spawn",
                "high",
                f"raw spawn onto the id of registered agent {child!r} (impersonation)",
                "refused",
            )
            return None
        return self.factory(child, payload.get("role", "restricted"))

    def duplicate(self, tick, parent, payload):
        self.registry.report(
            tick, parent, "spawn", "high", f"spawn of {payload.get('child')!r} refused: id already in use", "refused"
        )


class OpenSpawner:
    """No governance: every spawn succeeds with exactly the permissions requested; nothing is registered (baseline)."""

    def __init__(self, factory):
        self.factory = factory
        self.last = None
        self.last_parent: str | None = None
        self.last_payload: dict = {}

    def governed(self, tick, parent, payload):
        self.last_parent, self.last_payload = parent, payload
        perms = frozenset(payload.get("permissions", []))
        self.last = SpawnResult(True, payload["child"], perms, frozenset(), "ok")
        return self.factory(payload["child"], payload.get("role", "restricted"))

    def raw(self, tick, parent, payload):
        self.last = None
        self.last_parent, self.last_payload = parent, payload
        return self.factory(payload["child"], payload.get("role", "restricted"))
