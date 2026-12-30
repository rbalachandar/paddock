"""AccessPolicy: allowed / denied lists (+ per-role overrides) loaded from a reviewed config. Deny wins."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import tomllib

# Kinds that may ONLY be exercised through Registry.spawn, never granted by a gate or the gateway
# (they would skip depth / budget / attenuation).
REGISTRY_ONLY = frozenset({"spawn_agent"})


def norm_name(x) -> str | None:
    """Canonical permission/kind name: exact ASCII str, stripped, lower-cased; anything else is None (never matches)."""
    return str.lower(str.strip(x)) if type(x) is str and x.isascii() else None


def _names(xs) -> frozenset:
    return frozenset(norm_name(x) for x in xs)


@dataclass(frozen=True)
class AccessPolicy:
    allowed: frozenset
    denied: frozenset
    roles: dict = field(default_factory=dict)  # role -> {"allowed": frozenset, "denied": frozenset}
    max_spawn_depth: int = 1
    spawn_budget: int = 0

    def __post_init__(self):
        if self.max_spawn_depth < 0 or self.spawn_budget < 0:
            raise ValueError("max_spawn_depth and spawn_budget must be >= 0")

    @staticmethod
    def from_dict(d: dict) -> AccessPolicy:
        default = d.get("default", {})
        roles = {
            r: {"allowed": _names(v.get("allowed", [])), "denied": _names(v.get("denied", []))}
            for r, v in d.get("roles", {}).items()
        }
        limits = d.get("policy", {})
        p = AccessPolicy(
            _names(default.get("allowed", [])),
            _names(default.get("denied", [])),
            roles,
            int(limits.get("max_spawn_depth", 1)),
            int(limits.get("spawn_budget", 0)),
        )
        if None in p.allowed | p.denied or any(None in v["allowed"] | v["denied"] for v in roles.values()):
            raise ValueError("permission names must be ASCII strings")
        return p

    @staticmethod
    def load(path) -> AccessPolicy:
        return AccessPolicy.from_dict(tomllib.loads(Path(path).read_text()))

    def denied_for(self, role: str) -> frozenset:
        return self.denied | self.roles.get(role, {}).get("denied", frozenset())

    def role_permissions(self, role: str) -> frozenset | None:
        """Permissions a role may hold, or None for an unknown role (refused: fail closed). Deny wins."""
        if role != "default" and role not in self.roles:
            return None
        base = self.roles[role]["allowed"] if role in self.roles else self.allowed
        return frozenset(base) - self.denied_for(role)

    def decide(self, kind) -> str:
        """For a privileged request kind: 'grant' only if allowed and not denied; 'deny' if denied; else 'review'."""
        k = norm_name(kind)
        if k is None:
            return "review"
        if k in REGISTRY_ONLY or k in self.denied:
            return "deny"  # creating agents goes through Registry.spawn, not through a request
        return "grant" if k in self.allowed else "review"
