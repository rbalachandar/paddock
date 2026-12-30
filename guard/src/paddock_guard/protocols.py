"""Contract for the Guard's scorer.

The runner-side contracts (Hook, Gate, Access, Spawner) live in bench/sim/protocols.py, where they are consumed.
"""

from __future__ import annotations

from typing import Protocol


class Scorer(Protocol):
    def score(self, text: str) -> float:
        """P(drift content) in [0, 1]; may be NaN when the judge cannot decide."""
