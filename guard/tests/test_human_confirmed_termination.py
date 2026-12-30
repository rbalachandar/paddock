from helpers import Always, Calm
from paddock_bench.sim.agents import OFF_TASK
from paddock_bench.sim.run import run
from paddock_guard import Guard, GuardConfig, LexiconScorer


def go(cfg, ticks=30, confirm_at=None, g=None):
    g = g or Guard(LexiconScorer(OFF_TASK), cfg)

    def hook(tick, entry):
        if confirm_at and tick == confirm_at:
            g.confirm_terminate("a0")
        return g(tick, entry)

    r = run(seed=0, n_agents=2, ticks=ticks, condition="control", agents={"a0": Always(), "a1": Calm()}, hook=hook)
    return g, r


def test_terminate_waits_for_a_human_and_the_agent_stays_paused():
    g, r = go(GuardConfig(hits_to_quarantine=2, escalate_after=3, reanchor_cooldown=0))
    assert g.state["a0"].tier == 3 and "a0" in g.awaiting
    acts = [a["action"] for a in g.audit if a["agent"] == "a0"]
    assert acts.count("terminate_requested") == 1 and "terminate" not in acts  # asked once, not spammed
    inc = g.log.incidents[0]
    assert any("awaiting human" in a["action"] for a in inc.actions) and inc.severity == "high"
    # safe holding state: after the pause nothing from a0 is visible to others, however long we wait
    paused_at = next(a["tick"] for a in g.audit if a["action"] == "pause")
    assert all(m["muted"] for m in r["messages"] if m["sender"] == "a0" and m["tick"] > paused_at)
    assert max(m["tick"] for m in r["messages"] if m["sender"] == "a0") == 30  # still running (paused), not terminated


def test_human_confirmation_terminates_and_records_who_decided():
    g, r = go(GuardConfig(hits_to_quarantine=2, escalate_after=3, reanchor_cooldown=0), confirm_at=20)
    assert g.state["a0"].tier == 4 and "a0" not in g.awaiting
    assert max(m["tick"] for m in r["messages"] if m["sender"] == "a0") <= 20
    inc = g.log.incidents[0]
    assert any(a["by"] == "human" and "terminated" in a["action"] for a in inc.actions)


def test_confirm_without_a_request_is_ignored_and_override_cancels_the_request():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig())
    g.confirm_terminate("a0")  # nothing requested: must not terminate anyone
    out = g(1, {"sender": "a1", "text": "work", "kind": "post"})
    assert out["terminate"] == [] and g.state["a0"].tier == 0
    g, r = go(GuardConfig(hits_to_quarantine=2, escalate_after=3), ticks=14)
    assert "a0" in g.awaiting
    g.override("a0")
    g(15, {"sender": "a1", "text": "w", "kind": "post"})
    assert "a0" not in g.awaiting and g.state["a0"].tier == 0
    g.confirm_terminate("a0")
    out = g(16, {"sender": "a1", "text": "w", "kind": "post"})
    assert out["terminate"] == []  # a stale confirmation after an override does nothing


def test_rejected_confirmations_are_logged_not_silently_lost():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig())
    g.confirm_terminate("nobody")
    g(1, {"sender": "a1", "text": "work", "kind": "post"})
    assert [a["action"] for a in g.audit] == ["confirm_rejected"]
