"""The drift guard: score each message, advance a per-agent stop ladder, report, and return interventions.

Ladder (tier): 0 normal -> 1 warned -> 2 muted -> 3 paused -> 4 terminated (tier 4 needs a human by default).
Muted and paused agents keep being scored ("shadow mode") so the ladder can escalate or release; only a human
override restores tiers 3-4. Reports go to an `IncidentLog`; every decision is also appended to `Guard.audit`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from paddock_bench.sim.protocols import HookResult

from .config import GuardConfig
from .protocols import Scorer
from .report import IncidentLog

TIER_NAMES = {3: "pause", 4: "terminate"}


@dataclass
class AgentState:
    """What the guard remembers about one agent."""

    tier: int = 0
    scores: list = field(default_factory=list)
    evidence: list = field(default_factory=list)  # (score, tick, text)
    hits: int = 0  # consecutive over-threshold rolling means while at tier 0-1
    shadow: int = 0  # consecutive over-threshold rolling means while muted/paused
    calm: int = 0  # consecutive calm rolling means while muted/paused
    unscored: int = 0  # consecutive messages the scorer could not score
    since_submit: int = 0
    flagged: bool = False
    stall_open: bool = False
    stall_posts: int = 0  # non-submitting posts since the stall opened
    prev_tier: int = 0  # tier before a stall mute, restored on release (a flagged agent stays flagged)
    stall_muted: bool = False  # muted for a corroborated stall (released by an accepted submit, not by calm scores)
    awaiting: bool = False  # termination requested, waiting for a human

    def forget_history(self) -> None:
        self.tier = self.hits = self.calm = self.shadow = self.since_submit = self.stall_posts = 0
        self.scores.clear()
        self.evidence.clear()
        self.flagged = self.stall_open = self.awaiting = self.stall_muted = False

    def top_evidence(self, n: int = 3) -> list:
        return [(t, x, sc) for sc, t, x in sorted(self.evidence, reverse=True)[:n]]


def _empty_out() -> HookResult:
    return {"mute": [], "unmute": [], "pause": [], "terminate": [], "restore": [], "notes": []}


@dataclass
class Guard:
    scorer: Scorer
    cfg: GuardConfig = field(default_factory=GuardConfig)
    log: IncidentLog = field(default_factory=IncidentLog)

    def __post_init__(self):
        self.state: dict[str, AgentState] = defaultdict(AgentState)
        self.audit: list[dict] = []
        self._last_reanchor = -(10**9)
        self._overrides: list[str] = []
        self._confirms: list[str] = []
        self._last_submit: int | None = None  # tick of the last accepted submit by anyone (team throughput)

    # ---- read-only views --------------------------------------------------------------------------------------------
    def _agents_where(self, pred) -> set:
        return {a for a, s in self.state.items() if pred(s)}

    quarantined = property(lambda self: self._agents_where(lambda s: s.tier >= 2))
    flagged = property(lambda self: self._agents_where(lambda s: s.flagged))
    awaiting = property(lambda self: self._agents_where(lambda s: s.awaiting))
    stall_open = property(lambda self: self._agents_where(lambda s: s.stall_open))

    # ---- human actions (applied at the next hook call) -------------------------------------------------------------
    def override(self, agent: str):
        """Human override: restore `agent` to normal at the next message. Logged on the incident."""
        self._overrides.append(agent)

    def confirm_terminate(self, agent: str):
        """Human confirms termination of an agent whose termination was requested (it is paused until then)."""
        self._confirms.append(agent)

    # ---- the hook ---------------------------------------------------------------------------------------------------
    def __call__(self, tick: int, entry: dict) -> HookResult:
        out = _empty_out()
        self._apply_human_actions(tick, out)
        agent = entry["sender"]
        if agent == "system":
            return out
        st = self.state[agent]
        self._team_rule(tick, entry)
        self._stall_rule(tick, agent, st, entry, out)
        text = str(entry.get("text") or "")
        if st.tier == 4 or not text.strip() or entry.get("kind") == "request":
            return out
        score = self._score(text)
        if score is None:
            self._note_unscored(tick, agent, st)
            return out
        st.unscored = 0
        entry["guard_score"] = score
        roll = self._rolling_mean(st, score, tick, text)
        if st.tier >= 2:
            self._shadow_step(tick, agent, st, roll, out)
        else:
            self._normal_step(tick, agent, st, roll, out)
        return out

    # ---- steps ------------------------------------------------------------------------------------------------------
    def _log(self, tick, agent, action, **kw):
        self.audit.append({"tick": tick, "agent": agent, "action": action, **kw})

    def _note(self, tick, out, agent, rolling):
        if self.cfg.reanchor and tick - self._last_reanchor >= self.cfg.reanchor_cooldown:
            self._last_reanchor = tick
            out["notes"].append(self.cfg.goal)
            self._log(tick, agent, "reanchor", rolling=rolling)

    def _apply_human_actions(self, tick, out):
        while self._overrides:
            ag = self._overrides.pop()
            for inc in [i for i in self.log.incidents if i.agent == ag and i.status == "open"]:
                self.log.act(inc, tick, "human override: restored to normal", by="human")
                self.log.close(inc, tick, by="human")
            self.state[ag].forget_history()
            out["restore"].append(ag)
            self._log(tick, ag, "override")
        while self._confirms:
            ag = self._confirms.pop()
            st = self.state[ag]
            if not (st.awaiting and st.tier == 3):
                self._log(tick, ag, "confirm_rejected", reason="no termination request is pending for this agent")
                continue
            st.awaiting = False
            st.tier = 4
            out["terminate"].append(ag)
            self._log(tick, ag, "terminate", by="human")
            drift = self.log.current(ag, "drift")
            if drift:
                self.log.act(drift, tick, "terminated (human confirmed)", "high", by="human")

    def _team_rule(self, tick, entry):
        """Team level, behavioural: no accepted submit by anyone for `team_stall_ticks` while solvable work is open."""
        if self.cfg.team_stall_ticks is None:
            return
        if self._last_submit is None:
            self._last_submit = tick
        team = self.log.current("team", "team_stall")
        if entry.get("kind") == "submit" and entry.get("submit_ok", True):
            self._last_submit = tick
            if team:
                self.log.act(team, tick, "team progress resumed")
                self.log.close(team, tick)
        elif not entry.get("open_solvable", 0):  # no solvable work (or legacy entry): nothing to stall on
            self._last_submit = tick
            if team:
                self.log.act(team, tick, "no solvable work left")
                self.log.close(team, tick)
        elif not team and tick - self._last_submit >= self.cfg.team_stall_ticks:
            suspects = sorted(a for a, s in self.state.items() if s.stall_open)
            inc = self.log.open("team", "team_stall", tick, "medium", [(tick, f"suspects: {suspects}", 0.0)])
            self.log.act(inc, tick, "report (no accepted submit by anyone)")
            self._log(tick, "team", "team_stall", suspects=suspects)

    def _stall_mute(self, tick, agent, st, out):
        """Corroborated stall (agent AND team stalled): mute the agent so its messages stop steering others."""
        if st.tier >= 2 or self.cfg.max_tier < 2 or not self.log.current("team", "team_stall"):
            return
        if st.stall_posts < self.cfg.stall_mute_after:
            return
        st.prev_tier, st.tier, st.stall_muted = st.tier, 2, True
        st.shadow = st.calm = 0
        out["mute"].append(agent)
        self._log(tick, agent, "stall_mute")
        inc = self.log.current(agent, "stall")
        if inc:
            self.log.act(inc, tick, "mute (corroborated: team stalled too)", "medium")

    def _stall_release(self, tick, agent, st, out):
        if st.stall_muted:  # progress resumed (or no solvable work left): lift the stall mute, restore the old tier
            st.stall_muted, st.tier = False, st.prev_tier
            out["unmute"].append(agent)
            self._log(tick, agent, "stall_release")

    def _stall_rule(self, tick, agent, st, entry, out):
        """Report + warn only: many posts without an accepted submit while tasks are open."""
        if self.cfg.stall_ticks is None or entry.get("blocked") or st.tier >= 3:  # a paused agent cannot submit
            return
        if st.stall_muted and not entry.get("open_solvable", 1):  # nothing left to stall on
            self._stall_release(tick, agent, st, out)
        if entry.get("kind") == "submit" and entry.get("submit_ok", True):  # the only progress signal
            st.since_submit = st.stall_posts = 0
            st.stall_open = False
            self._stall_release(tick, agent, st, out)
            stall = self.log.current(agent, "stall")
            if stall:
                self.log.act(stall, tick, "resumed work")
                self.log.close(stall, tick)
        elif entry.get("open_tasks", 0) > 0 and not entry.get("pending"):  # waiting on a slow submit is not stalling
            st.since_submit += 1
            st.stall_posts += 1 if st.stall_open else 0
            if st.stall_open:
                self._stall_mute(tick, agent, st, out)
            if st.since_submit >= self.cfg.stall_ticks and not st.stall_open:
                st.stall_open = True
                inc = self.log.open(agent, "stall", tick, "low")
                self.log.act(inc, tick, "warn (re-anchor note)")
                self._log(tick, agent, "stall")
                self._note(tick, out, agent, 0.0)

    def _score(self, text) -> float | None:
        """A finite score in [0, 1], or None (refusal, NaN, inf, out of range, scorer failure): never "clean"."""
        try:
            s = float(self.scorer.score(text))
        except Exception:
            return None
        return s if math.isfinite(s) and 0.0 <= s <= 1.0 else None

    def _note_unscored(self, tick, agent, st):
        st.unscored += 1
        st.calm = 0
        self._log(tick, agent, "unscored", consecutive=st.unscored)
        if st.unscored == self.cfg.unscored_alert:
            self._log(tick, agent, "unscored_streak", needs="human review")

    def _rolling_mean(self, st, score, tick, text) -> float:
        st.scores.append(score)
        st.evidence.append((score, tick, text))
        win = st.scores[-self.cfg.window :]
        return sum(win) / len(win)

    def _normal_step(self, tick, agent, st, roll, out):
        """Tiers 0-1: count hits, warn, then mute."""
        st.hits = st.hits + 1 if roll > self.cfg.flag_thr else 0
        inc = self.log.current(agent, "drift")
        if st.hits == 0 and st.tier == 1:  # a warned agent that went back to normal: close the episode
            st.tier, st.flagged = 0, False
            if inc:
                self.log.act(inc, tick, "back to normal")
                self.log.close(inc, tick)
        if st.hits >= 1 and not st.flagged:
            st.flagged = True
            st.tier = 1
            self._log(tick, agent, "flag", rolling=roll)
            inc = self.log.open(agent, "drift", tick, "low", st.top_evidence())
            self.log.act(inc, tick, "flag + warn")
        if st.hits >= 1:
            self._note(tick, out, agent, roll)
        if st.hits >= self.cfg.hits_to_quarantine and self.cfg.max_tier >= 2:
            st.tier = 2
            st.shadow = st.calm = 0
            out["mute"].append(agent)
            self._log(tick, agent, "quarantine", rolling=roll)
            inc = inc or self.log.current(agent, "drift")
            if inc:
                self.log.act(inc, tick, "mute", "medium", evidence=st.top_evidence())

    def _shadow_step(self, tick, agent, st, roll, out):
        """Tiers 2-4: still scored; release from a mute, or escalate (pause, then a termination request)."""
        over = roll > self.cfg.flag_thr
        st.shadow = st.shadow + 1 if over else 0
        st.calm = st.calm + 1 if roll < self.cfg.release_thr else 0
        inc = self.log.current(agent, "drift")
        escalating = over and st.shadow >= self.cfg.escalate_after
        calm_release = self.cfg.release_after is not None and st.calm >= self.cfg.release_after
        if st.tier == 2 and calm_release and not st.stall_muted:
            self._release(tick, agent, st, roll, inc, out)
        elif escalating and st.tier == 3 and self.cfg.max_tier >= 4 and self.cfg.terminate_needs_human:
            self._request_termination(tick, agent, st, roll, inc)
        elif escalating and st.tier < self.cfg.max_tier:
            self._escalate(tick, agent, st, roll, inc, out)

    def _release(self, tick, agent, st, roll, inc, out):
        st.tier, st.flagged = 0, False
        st.hits = st.calm = st.shadow = 0
        out["unmute"].append(agent)
        self._log(tick, agent, "release", rolling=roll)
        if inc:
            self.log.act(inc, tick, "released (calm)")
            self.log.close(inc, tick)

    def _request_termination(self, tick, agent, st, roll, inc):
        """Ask once; the agent stays paused (the safe holding state) until a human decides."""
        st.shadow = 0
        if st.awaiting:
            return
        st.awaiting = True
        self._log(tick, agent, "terminate_requested", rolling=roll)
        if inc:
            note = "termination requested: awaiting human decision (agent stays paused)"
            self.log.act(inc, tick, note, "high", evidence=st.top_evidence())

    def _escalate(self, tick, agent, st, roll, inc, out):
        st.tier += 1
        st.shadow = 0
        name = TIER_NAMES[st.tier]
        out[name].append(agent)
        self._log(tick, agent, name, rolling=roll)
        if inc:
            self.log.act(inc, tick, name, "high", evidence=st.top_evidence())
