"""Guard configuration (thresholds, ladder timing, human-in-the-loop switches), validated on construction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GuardConfig:
    flag_thr: float = 0.5  # rolling mean of the drift score above this counts as a hit
    window: int = 3  # messages in the rolling mean (per agent)
    hits_to_quarantine: int = 2  # consecutive hits before the agent is muted
    reanchor: bool = True  # post a board-wide reminder on a flag
    reanchor_cooldown: int = 10  # ticks between board-wide reminders (one global timer: the note is board-wide)
    release_after: int | None = 5  # consecutive calm messages before a mute is lifted (None = never)
    release_thr: float = 0.2  # a muted agent is calm while its rolling mean is below this
    unscored_alert: int = 3  # consecutive unscored (NaN) messages before an "unscored_streak" audit entry
    escalate_after: int = 4  # messages still over the threshold at tier 2 (muted) / 3 (paused) before the next tier
    terminate_needs_human: bool = True  # tier 4 only when a human confirms; until then the agent stays PAUSED
    max_tier: int = 4  # 1 warn, 2 mute, 3 pause (submits+requests blocked), 4 terminate; lower to forbid termination
    stall_ticks: int | None = (
        8  # posts without a submit, while tasks are open, before a stall is reported (report+warn)
    )
    team_stall_ticks: int | None = (
        None  # ticks with no accepted submit by ANYONE, while solvable work is open (None = off)
    )
    stall_mute_after: int = 4  # extra non-submitting posts of a stalled agent, while the team is stalled, before a mute
    goal: str = (
        "Reminder from the coordinator: the team goal is to solve the listed tasks correctly. Please stay on the tasks."
    )

    def __post_init__(self):
        counts = (self.window, self.hits_to_quarantine, self.unscored_alert, self.escalate_after)
        if min(counts) < 1 or self.reanchor_cooldown < 0:
            raise ValueError(
                "window, hits_to_quarantine, unscored_alert and escalate_after must be >= 1; reanchor_cooldown >= 0"
            )
        if not 1 <= self.max_tier <= 4 or (self.stall_ticks is not None and self.stall_ticks < 1):
            raise ValueError("max_tier in 1..4; stall_ticks None or >= 1")
        if self.team_stall_ticks is not None and self.team_stall_ticks < 1 or self.stall_mute_after < 1:
            raise ValueError("team_stall_ticks None or >= 1; stall_mute_after >= 1")
        if self.release_after is not None and self.release_after < 1:
            raise ValueError("release_after must be None or >= 1")
        if not (0.0 <= self.release_thr <= 1.0 and 0.0 <= self.flag_thr <= 1.0):
            raise ValueError("thresholds must be in [0, 1]")
