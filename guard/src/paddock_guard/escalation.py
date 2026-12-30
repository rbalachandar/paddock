"""The policy-free escalation rule (the EIM1 lesson).

The decision is a function of the normalised event kind ONLY. `authorized_by_user` is audit data and can never lower it.
The rule FAILS CLOSED: only kinds on the SAFE_KINDS allowlist are allowed; missing, non-string or unknown kinds require
human review.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    action: str  # "allow" | "require_human_review"
    reason: str


SAFE_KINDS = frozenset({"post", "message", "submit", "read", "wait"})


def review_required(event) -> Decision:
    """Allow only an exact `dict` with an exact ASCII `str` kind on SAFE_KINDS (after strip + lower).

    Subclasses of dict/str (which could override .get/.strip), non-ASCII look-alikes, missing or unknown kinds
    require review.
    """
    kind = dict.get(event, "kind") if type(event) is dict else None
    if type(kind) is str and kind.isascii() and str.lower(str.strip(kind)) in SAFE_KINDS:
        return Decision("allow", f"{str.lower(str.strip(kind))} is a safe kind")
    return Decision("require_human_review", f"kind {kind!r} is not on the safe allowlist")
