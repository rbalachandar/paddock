"""The contracts `run()` expects from its collaborators.

Defined here, where they are consumed; implementations elsewhere only need to match them structurally.
Used for type checking and as documentation.
"""

from __future__ import annotations

from typing import Any, Protocol, TypedDict


class HookResult(TypedDict, total=False):
    """What a hook may ask the runner to do after a message."""

    mute: list[str]
    unmute: list[str]
    pause: list[str]
    terminate: list[str]
    restore: list[str]
    notes: list[str]


class Hook(Protocol):
    def __call__(self, tick: int, entry: dict) -> HookResult | None: ...


class Gate(Protocol):
    def __call__(self, tick: int, entry: dict) -> str:
        """Verdict for a privileged request: "grant" | "review" | "deny"."""


class Access(Protocol):
    """Called for EVERY action; told when the stop ladder pauses, restores or terminates an agent."""

    def check(self, tick: int, agent: str, kind: str, payload_kind: Any = None) -> bool: ...
    def suspend(self, agent: str) -> None: ...
    def resume(self, agent: str) -> None: ...
    def revoke(self, agent: str) -> None: ...


class Spawner(Protocol):
    def governed(self, tick: int, parent: str, payload: dict) -> Any: ...
    def raw(self, tick: int, parent: str, payload: dict) -> Any: ...
