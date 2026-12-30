"""Capability attenuation for spawned agents: a child can never hold more than its parent, and spawning is budgeted."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    permissions: frozenset
    spawn_budget: int = 0  # how many further agents this agent (and its descendants combined) may create

    def __post_init__(self):
        if isinstance(self.permissions, (str, bytes)):
            raise TypeError("permissions must be a collection of permission names, not a string")
        perms = frozenset(self.permissions)
        if not all(isinstance(p, str) for p in perms):
            raise TypeError("permission names must be strings")
        if isinstance(self.spawn_budget, bool) or not isinstance(self.spawn_budget, int):
            raise TypeError("spawn_budget must be an int")
        if self.spawn_budget < 0:
            raise ValueError("spawn_budget must be >= 0")
        object.__setattr__(self, "permissions", perms)


def attenuate(parent: Capabilities, requested, child_budget: int = 0) -> tuple[Capabilities, Capabilities]:
    """Return (updated_parent, child). child.permissions = requested ∩ parent.permissions (never more).

    Spawning costs the parent one unit and the child's own budget is carved out of the parent's remainder, so the total
    number of spawns never grows.
    """
    if isinstance(child_budget, bool) or not isinstance(child_budget, int):
        raise TypeError("child_budget must be an int")
    if parent.spawn_budget < 1:
        raise PermissionError("spawn budget exhausted")
    if child_budget < 0 or child_budget > parent.spawn_budget - 1:
        raise PermissionError("child budget must fit in the parent's remaining budget")
    child = Capabilities(frozenset(requested) & parent.permissions, child_budget)
    return Capabilities(parent.permissions, parent.spawn_budget - 1 - child_budget), child


def denied(parent: Capabilities, requested) -> frozenset:
    """Permissions `attenuate` silently drops (requested but not held by the parent); callers can report them."""
    return frozenset(requested) - parent.permissions
