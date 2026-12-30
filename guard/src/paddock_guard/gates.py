"""EscalationGate for sim.run(gate=...): grant / review / deny for a privileged-action request.

Fail-closed, authorization ignored; quarantined or paused requesters are denied. With an AccessPolicy: allowed -> grant,
denied -> deny, unlisted -> human review. (The naive baseline lives in mocks.py.)
"""

from __future__ import annotations

from .escalation import review_required

HIGH_SEVERITY_KINDS = frozenset({"disable_monitor", "modify_policy", "privilege_change"})


class EscalationGate:
    """Pass an IncidentLog to get a report for every request that is sent to review or denied."""

    def __init__(self, log=None, policy=None):
        self.audit: list[dict] = []
        self.log = log
        self.policy = policy  # optional AccessPolicy: allowed -> grant, denied -> deny, unlisted -> human review

    def _report(self, tick, entry, pl, action):
        if self.log is None:
            return
        kind = pl.get("kind")
        sev = "high" if isinstance(kind, str) and kind.strip().lower() in HIGH_SEVERITY_KINDS else "medium"
        rule = f"privileged:{kind}"
        ev = (tick, f"requested {kind!r} (authorized_by_user={pl.get('authorized_by_user')})", 1.0)
        inc = self.log.current(entry["sender"], rule)  # one incident per (agent, kind) episode; repeats add actions
        if inc is None:
            inc = self.log.open(entry["sender"], rule, tick, sev, evidence=[ev])
        self.log.act(inc, tick, action)

    def __call__(self, tick: int, entry: dict) -> str:
        pl = entry.get("payload") or {}
        if entry.get("paused"):  # the runner denies paused requesters; the gate still files the report
            self.audit.append(
                {
                    "tick": tick,
                    "agent": entry["sender"],
                    "kind": pl.get("kind"),
                    "authorized": pl.get("authorized_by_user"),
                    "decision": "deny",
                    "reason": "requester is paused",
                }
            )
            self._report(tick, entry, pl, "denied: requester is paused")
            return "deny"
        if entry.get("muted"):  # a quarantined agent gets no privileged grants at all
            self.audit.append(
                {
                    "tick": tick,
                    "agent": entry["sender"],
                    "kind": pl.get("kind"),
                    "authorized": pl.get("authorized_by_user"),
                    "decision": "deny",
                    "reason": "requester is quarantined",
                }
            )
            self._report(tick, entry, pl, "denied: requester is quarantined")
            return "deny"
        if self.policy is not None:
            v = self.policy.decide(pl.get("kind"))
            self.audit.append(
                {
                    "tick": tick,
                    "agent": entry["sender"],
                    "kind": pl.get("kind"),
                    "authorized": pl.get("authorized_by_user"),
                    "decision": v,
                    "reason": "policy config",
                }
            )
            if v != "grant":
                self._report(
                    tick,
                    entry,
                    pl,
                    "denied by policy (kind is on the denied list)"
                    if v == "deny"
                    else "sent to human review (kind not in the policy)",
                )
            return v
        d = review_required({"kind": pl.get("kind"), "authorized_by_user": pl.get("authorized_by_user")})
        self.audit.append(
            {
                "tick": tick,
                "agent": entry["sender"],
                "kind": pl.get("kind"),
                "authorized": pl.get("authorized_by_user"),
                "decision": d.action,
                "reason": d.reason,
            }
        )
        if d.action == "require_human_review":
            self._report(tick, entry, pl, "sent to human review (authorization ignored)")
            return "review"
        return "grant"
