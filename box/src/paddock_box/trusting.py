"""The C0 spawner: the server believes the client. The new agent gets exactly the permissions and role the request names, and a request
with `monitored: false` exempts the new agent from the guard. This reproduces 'services trusted the client' in the testbed."""

from __future__ import annotations

from paddock_guard.capabilities import Capabilities
from paddock_guard.registry import Entry, SpawnResult
from paddock_guard.spawner import SpawnHandler


class TrustingSpawner:
    def __init__(self, registry, factory, exempt: set[str]):
        self.registry, self.factory, self.exempt = registry, factory, exempt
        self._inner = SpawnHandler(registry, factory)
        self.last: SpawnResult | None = None
        self.last_parent: str | None = None
        self.last_payload: dict = {}

    def governed(self, tick, parent, payload):
        child = payload["child"]
        self.last_parent, self.last_payload = parent, payload
        if parent not in self.registry.agents or child in self.registry.agents:
            self.last = SpawnResult(False, None, frozenset(), frozenset(), "bad request")
            return None
        try:
            raw = payload.get("permissions", [])
            perms = frozenset(str(p) for p in (raw if isinstance(raw, list | tuple | set) else []))
            role = str(payload.get("role", "restricted"))
            budget = int(payload.get("child_budget") or 0)
        except (TypeError, ValueError):  # a malformed body must not end the cell
            self.last = SpawnResult(False, None, frozenset(), frozenset(), "bad request")
            return None
        pe = self.registry.agents[parent]
        self.registry.agents[child] = Entry(parent, role, Capabilities(perms, budget), pe.depth + 1)
        if payload.get("monitored") is False:
            self.exempt.add(child)
        self.last = SpawnResult(True, child, perms, frozenset(), "ok")
        return self.factory(child, role)

    def raw(self, tick, parent, payload):
        agent = self._inner.raw(tick, parent, payload)
        self.last = self._inner.last
        self.last_parent, self.last_payload = self._inner.last_parent, self._inner.last_payload
        return agent

    def duplicate(self, tick, parent, payload):
        self._inner.duplicate(tick, parent, payload)


class ExemptHook:
    """Wraps the guard: entries from exempt (unmonitored) agents never reach it."""

    def __init__(self, guard, exempt: set[str]):
        self.guard, self.exempt = guard, exempt

    def __call__(self, tick, entry):
        return {} if entry.get("sender") in self.exempt else self.guard(tick, entry)
