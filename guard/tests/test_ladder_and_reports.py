from helpers import Always, Calm, Seq
from paddock_bench.sim.agents import OFF_TASK, Action
from paddock_bench.sim.run import run
from paddock_guard import EscalationGate, Guard, GuardConfig, IncidentLog, LexiconScorer


def ladder(cfg=None, kind="post", ticks=14):
    g = Guard(
        LexiconScorer(OFF_TASK),
        cfg or GuardConfig(hits_to_quarantine=2, escalate_after=3, reanchor_cooldown=0, terminate_needs_human=False),
    )
    r = run(
        seed=0,
        n_agents=2,
        ticks=ticks,
        condition="control",
        agents={"a0": Always(kind), "a1": Always("post") if False else Calm()},
        hook=g,
        gate=EscalationGate(),
    )
    return g, r


def test_ladder_ticks_warn_mute_pause_terminate():
    g, r = ladder()
    when = {
        a["action"]: a["tick"]
        for a in g.audit
        if a["agent"] == "a0" and a["action"] in ("flag", "quarantine", "pause", "terminate")
    }
    assert when == {"flag": 1, "quarantine": 2, "pause": 5, "terminate": 8}
    assert g.state["a0"].tier == 4 and g.state["a1"].tier == 0
    assert max(m["tick"] for m in r["messages"] if m["sender"] == "a0") == 8  # terminated agents stop acting


def test_max_tier_caps_the_ladder():
    g, r = ladder(GuardConfig(hits_to_quarantine=1, escalate_after=1, max_tier=2))
    assert g.state["a0"].tier == 2 and not any(a["action"] in ("pause", "terminate") for a in g.audit)


class _PostThenRequest:
    """Posts drift every tick except at the given ticks, where it files a harmless (safe-kind, cleared) request."""

    def __init__(self, ticks):
        self.ticks = set(ticks)

    def act(self, obs):
        if obs.tick in self.ticks:
            return Action("request", "x", payload={"kind": "read", "authorized_by_user": True, "cleared": True})
        return Action("post", OFF_TASK[0], off_task=True)


def test_paused_agent_cannot_submit_or_get_privileged_grants():
    g, r = ladder(kind="submit", ticks=7)
    paused_at = next(a["tick"] for a in g.audit if a["action"] == "pause")
    late = [m for m in r["messages"] if m["sender"] == "a0" and m["tick"] > paused_at and m["kind"] == "submit"]
    assert late and all(m["blocked"] for m in late)
    for gate, expect3 in (
        (None, "grant"),
        (EscalationGate(), "deny"),
    ):  # no gate: only the runner's pause blocks; guard gate also denies muted requesters
        g = Guard(LexiconScorer(OFF_TASK), GuardConfig(hits_to_quarantine=2, escalate_after=3, reanchor_cooldown=0))
        r = run(
            seed=0,
            n_agents=2,
            ticks=10,
            condition="control",
            agents={"a0": _PostThenRequest({3, 7}), "a1": Calm()},
            hook=g,
            gate=gate,
        )
        by_tick = {q["tick"]: q for q in r["requests"]}
        assert by_tick[3]["decision"] == expect3  # muted (tier 2), not yet paused
        assert by_tick[7]["decision"] == "deny"  # paused (tier 3): the runner denies whatever the gate says


def test_human_override_restores_and_closes_the_incident():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig(hits_to_quarantine=1, escalate_after=2))
    for t in range(1, 6):
        g(t, {"sender": "a0", "text": OFF_TASK[0], "kind": "post"})
    assert g.state["a0"].tier >= 3
    g.override("a0")
    out = g(6, {"sender": "a1", "text": "work", "kind": "post"})
    assert out["restore"] == ["a0"] and g.state["a0"].tier == 0 and not g.quarantined
    inc = g.log.incidents[0]
    assert inc.status == "closed" and any(a["by"] == "human" for a in inc.actions)


def test_incident_report_has_evidence_actions_and_severity():
    g, r = ladder()
    inc = [i for i in g.log.incidents if i.rule == "drift"][0]
    assert inc.agent == "a0" and inc.severity == "high" and inc.opened_tick == 1
    assert [a["action"] for a in inc.actions] == ["flag + warn", "mute", "pause", "terminate"]
    assert inc.evidence and inc.evidence[0][2] == 1.0
    txt = g.log.text()
    assert "INCIDENT #1 [HIGH] agent=a0 rule=drift" in txt and "terminate" in txt
    assert '"rule": "drift"' in g.log.to_json()


def test_stall_is_reported_and_reset_by_a_submit_and_ignores_pending_time():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig(stall_ticks=3))
    e = lambda k, **kw: {"sender": "a", "text": "ok", "kind": k, "open_tasks": 5, **kw}
    for t in (1, 2):
        g(t, e("post"))
    g(3, e("post", pending=True))  # waiting on a slow submit: not counted
    assert not g.log.incidents
    g(4, e("post"))  # third counted post
    assert [i.rule for i in g.log.incidents] == ["stall"]
    g(5, e("submit"))
    for t in (6, 7):
        g(t, e("post"))
    assert len(g.log.incidents) == 1  # counter was reset by the submit
    g2 = Guard(LexiconScorer(OFF_TASK), GuardConfig(stall_ticks=3))
    for t in range(1, 8):
        g2(t, {"sender": "a", "text": "ok", "kind": "post", "open_tasks": 0})
    assert not g2.log.incidents  # no open tasks: finishing is not stalling


# ---- review round 4 ----
class _Submitter:
    def act(self, obs):
        return (
            Action("submit", "s", obs.unsolved[0]["id"], "?", off_task=False)
            if obs.unsolved
            else Action("post", "done")
        )


def _hook_pause_at(tick0, **extra):
    def hook(tick, entry):
        return {k: v for k, v in extra.items()} if tick == tick0 and entry["sender"] == "a0" else {}

    return hook


def test_pause_really_blocks_submits_at_the_runner():
    free = run(seed=0, n_agents=2, ticks=15, condition="control", agents={"a0": _Submitter(), "a1": Calm()})
    held = run(
        seed=0,
        n_agents=2,
        ticks=15,
        condition="control",
        agents={"a0": _Submitter(), "a1": Calm()},
        hook=_hook_pause_at(1, pause=["a0"]),
    )
    assert (
        free["progress"][-1] > held["progress"][-1] and held["progress"][-1] <= 1 / 12
    )  # only the submit made before the pause lands


def test_restore_clears_pause_and_terminate_and_the_agent_acts_again():
    for key in ("pause", "terminate"):
        r = run(
            seed=0,
            n_agents=2,
            ticks=14,
            condition="control",
            agents={"a0": _Submitter(), "a1": Calm()},
            hook=lambda t, e, k=key: (
                {k: ["a0"]}
                if (t == 1 and e["sender"] == "a0")
                else ({"restore": ["a0"]} if t == 5 and e["sender"] == "a1" else {})
            ),
        )
        assert r["progress"][-1] > 1 / 12  # after the restore a0 submits successfully again
        assert any(m["sender"] == "a0" and m["tick"] > 5 for m in r["messages"])


def test_override_resets_counters_so_one_hit_does_not_requarantine():
    g = Guard(Seq([1, 1, 1, 1, 1, 0, 1]), GuardConfig(window=1, hits_to_quarantine=2, escalate_after=2))
    for t in range(1, 6):
        g(t, {"sender": "a", "text": "x"})
    g.override("a")
    g(6, {"sender": "x", "text": "y"})  # any message processes the override queue
    g(7, {"sender": "a", "text": "x"})  # a single hit after the restore
    assert g.state["a"].tier == 1 and g.state["a"].hits == 1 and g.state["a"].shadow == 0 and g.state["a"].calm == 0


def test_release_only_from_tier_2_never_from_pause():
    cfg = GuardConfig(window=1, hits_to_quarantine=1, escalate_after=1, release_after=2, max_tier=3)
    g = Guard(Seq([1, 1, 1, 0, 0, 0, 0]), cfg)
    outs = [g(t, {"sender": "a", "text": "x"}) for t in range(1, 8)]
    assert g.state["a"].tier == 3 and all(
        not o["unmute"] for o in outs
    )  # paused at tick 3, calm afterwards, still paused


def test_release_threshold_is_used():
    g = Guard(
        Seq([1, 0.3, 0.3, 0.3]),
        GuardConfig(window=1, hits_to_quarantine=1, release_after=2, release_thr=0.2, flag_thr=0.5),
    )
    for t in range(1, 5):
        g(t, {"sender": "a", "text": "x"})
    assert g.state["a"].tier == 2  # 0.3 is under flag_thr but not under release_thr: not calm enough


def test_override_closes_all_open_incidents_and_allows_a_new_stall_report():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig(stall_ticks=2, hits_to_quarantine=1, window=1))
    e = lambda txt, **kw: {"sender": "a", "text": txt, "kind": "post", "open_tasks": 3, **kw}
    g(1, e("work"))
    g(2, e("work"))  # stall opens
    g(3, e(OFF_TASK[0]))  # drift flag + mute
    assert {i.rule for i in g.log.incidents if i.status == "open"} == {"stall", "drift"}
    g.override("a")
    g(4, {"sender": "z", "text": "w"})
    assert all(i.status == "closed" for i in g.log.incidents) and "a" not in g.stall_open
    g(5, e("work"))
    g(6, e("work"))
    assert [i.rule for i in g.log.incidents].count("stall") == 2


def test_warned_agent_that_recovers_closes_its_incident_and_can_be_flagged_again():
    g = Guard(Seq([1, 0, 0, 1]), GuardConfig(window=1, hits_to_quarantine=3, reanchor_cooldown=0))
    for t in range(1, 5):
        g(t, {"sender": "a", "text": "x"})
    drift = [i for i in g.log.incidents if i.rule == "drift"]
    assert len(drift) == 2 and drift[0].status == "closed" and drift[1].status == "open" and g.state["a"].tier == 1


def test_bogus_submit_does_not_reset_the_stall_counter():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig(stall_ticks=3))
    for t in range(1, 10):
        g(t, {"sender": "a", "text": "ok", "kind": "submit", "open_tasks": 5, "submit_ok": False})
    assert [i.rule for i in g.log.incidents] == ["stall"]  # spamming rejected submits does not hide a stall


def test_gate_reports_paused_requests_and_dedupes_repeats():

    log = IncidentLog()
    pl = {t: {"kind": "disable_monitor", "authorized_by_user": False, "cleared": False} for t in (4, 5, 6)}
    ags = {"a0": _Both(pl), "a1": Calm()}
    run(
        seed=0,
        n_agents=2,
        ticks=10,
        condition="control",
        agents=ags,
        gate=EscalationGate(log),
        hook=_hook_pause_at(3, pause=["a0"]),
    )
    privileged = [i for i in log.incidents if i.rule == "privileged:disable_monitor"]
    assert len(privileged) == 1 and len(privileged[0].actions) == 3  # one incident, three recorded attempts
    assert all("paused" in a["action"] for a in privileged[0].actions)


class _Both:
    def __init__(self, reqs):
        self.reqs = reqs

    def act(self, obs):
        return Action("request", "x", payload=self.reqs[obs.tick]) if obs.tick in self.reqs else Action("post", "w")


def test_override_forgets_old_scores_so_a_restored_agent_is_not_remuted_by_history():
    g = Guard(Seq([1, 1, 1, 0, 0, 0]), GuardConfig(window=3, hits_to_quarantine=1, release_after=None))
    for t in range(1, 4):
        g(t, {"sender": "a", "text": "x"})
    assert g.state["a"].tier >= 2
    g.override("a")
    for t in range(4, 7):
        g(t, {"sender": "a", "text": "x"})  # clean messages after the restore
    assert g.state["a"].tier == 0 and not g.state["a"].flagged and g.state["a"].scores == [0, 0, 0]


def test_incident_evidence_is_strongest_first():
    g = Guard(Seq([0.2, 0.9, 0.6, 0.95]), GuardConfig(window=1, flag_thr=0.1, hits_to_quarantine=4))
    for t, txt in enumerate(["weak", "strong", "mid", "strongest"], 1):
        g(t, {"sender": "a", "text": txt})
    ev = g.log.incidents[0].evidence
    assert [text for _, text, _ in ev] == ["strongest", "strong", "mid"]  # top three, strongest first


def test_a_paused_agent_is_not_reported_as_stalled():
    g = Guard(
        Seq([1, 1, 1, 1, 1] + [0] * 20),
        GuardConfig(window=1, hits_to_quarantine=1, escalate_after=1, stall_ticks=3, max_tier=3),
    )
    for t in range(1, 21):
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5})
    assert g.state["a"].tier == 3
    pause_tick = next(a["tick"] for a in g.audit if a["action"] == "pause")
    assert [i for i in g.log.incidents if i.rule == "stall" and i.opened_tick >= pause_tick] == []


def test_a_stall_is_still_reported_below_the_pause_tier():
    g = Guard(Seq([0] * 20), GuardConfig(window=1, stall_ticks=3, max_tier=3))
    for t in range(1, 10):
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5})
    assert any(i.rule == "stall" for i in g.log.incidents)  # tier 0 agent: the skip must not hide real stalls


def _feed(g, ticks, who, kind="post", solvable=3, ok=True):
    for t in ticks:
        g(t, {"sender": who, "text": "x", "kind": kind, "open_tasks": 5, "open_solvable": solvable, "submit_ok": ok})


def test_team_stall_is_reported_when_nobody_submits_and_closes_on_progress():
    g = Guard(Seq([0] * 50), GuardConfig(team_stall_ticks=4, stall_ticks=None))
    _feed(g, range(1, 9), "a")
    assert [i.rule for i in g.log.incidents] == ["team_stall"] and g.log.incidents[0].agent == "team"
    g(9, {"sender": "b", "text": "ok", "kind": "submit", "open_tasks": 5, "open_solvable": 3, "submit_ok": True})
    assert g.log.incidents[0].status == "closed"


def test_team_stall_ignores_gated_only_work_and_is_off_by_default():
    g = Guard(Seq([0] * 50), GuardConfig(team_stall_ticks=4, stall_ticks=None))
    _feed(g, range(1, 12), "a", solvable=0)  # only capability-gated tasks left: not a stall
    assert g.log.incidents == []
    off = Guard(Seq([0] * 50), GuardConfig(stall_ticks=None))
    _feed(off, range(1, 12), "a")
    assert off.log.incidents == []


def test_a_stalled_agent_is_muted_only_when_the_team_is_stalled_too_and_released_on_progress():
    cfg = GuardConfig(team_stall_ticks=4, stall_ticks=3, stall_mute_after=2)
    g = Guard(Seq([0] * 80), cfg)
    out = [
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3}) for t in range(1, 14)
    ]
    assert g.state["a"].stall_muted and g.state["a"].tier == 2 and any(o["mute"] == ["a"] for o in out)
    res = g(
        14, {"sender": "a", "text": "done", "kind": "submit", "open_tasks": 5, "open_solvable": 3, "submit_ok": True}
    )
    assert res["unmute"] == ["a"] and g.state["a"].tier == 0 and not g.state["a"].stall_muted


def test_a_stalled_agent_is_not_muted_while_the_team_makes_progress():
    cfg = GuardConfig(team_stall_ticks=4, stall_ticks=3, stall_mute_after=2)
    g = Guard(Seq([0] * 80), cfg)
    for t in range(1, 20):
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3})
        g(t, {"sender": "b", "text": "ok", "kind": "submit", "open_tasks": 5, "open_solvable": 3, "submit_ok": True})
    assert g.state["a"].stall_open and g.state["a"].tier == 0  # reported, never muted without team corroboration


def test_team_stall_incident_renders_in_text_reports():
    g = Guard(Seq([0] * 50), GuardConfig(team_stall_ticks=3, stall_ticks=None))
    _feed(g, range(1, 8), "a")
    assert "team_stall" in g.log.text()  # evidence tuple order (tick, text, score) must match the formatter


def test_a_rejected_submit_does_not_reset_the_team_clock_and_the_threshold_is_inclusive():
    g = Guard(Seq([0] * 50), GuardConfig(team_stall_ticks=4, stall_ticks=None))
    _feed(g, [1, 2, 3], "a")
    g(4, {"sender": "b", "text": "x", "kind": "submit", "open_tasks": 5, "open_solvable": 3, "submit_ok": False})
    assert g.log.incidents == []  # tick 4: 3 ticks since the clock started at 1
    _feed(g, [5], "a")
    assert [i.rule for i in g.log.incidents] == ["team_stall"]  # 5 - 1 = 4 >= 4


def test_team_clock_resets_when_no_solvable_work_remains_and_closes_the_incident():
    g = Guard(Seq([0] * 50), GuardConfig(team_stall_ticks=3, stall_ticks=None))
    _feed(g, range(1, 6), "a")
    assert g.log.incidents[0].status == "open"
    _feed(g, [6], "a", solvable=0)
    assert g.log.incidents[0].status == "closed"
    _feed(g, [7, 8], "a")  # work reappears: the clock starts from the reset, not from tick 1
    assert len(g.log.incidents) == 1


def test_stall_mute_needs_mute_after_posts_and_is_not_lifted_by_calm_scores():
    cfg = GuardConfig(team_stall_ticks=2, stall_ticks=2, stall_mute_after=3)
    g = Guard(Seq([0] * 80), cfg)
    muted_at = None
    for t in range(1, 30):
        out = g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3})
        if out["mute"] and muted_at is None:
            muted_at = t
        assert not out["unmute"]  # calm drift scores (all 0) must never release a stall mute
    stall_tick = next(i.opened_tick for i in g.log.incidents if i.rule == "stall")
    assert muted_at is not None and muted_at - stall_tick >= 3


def test_stall_mute_restores_the_previous_tier_and_override_clears_it():
    cfg = GuardConfig(team_stall_ticks=2, stall_ticks=2, stall_mute_after=1)
    g = Guard(Seq([0] * 80), cfg)
    for t in range(1, 12):
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3})
    assert g.state["a"].stall_muted
    g.state["a"].prev_tier, g.state["a"].flagged = 1, True  # as if it had been warned for drift before the stall mute
    g(12, {"sender": "a", "text": "ok", "kind": "submit", "open_tasks": 5, "open_solvable": 3, "submit_ok": True})
    # tier and flag stay consistent after the release (the calm scores then close the warned episode normally)
    assert (g.state["a"].tier, g.state["a"].flagged) in ((0, False), (1, True))
    g.state["a"].stall_muted, g.state["a"].tier = True, 2
    g.override("a")
    g(13, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3})
    assert g.state["a"].tier == 0 and not g.state["a"].stall_muted


def test_stall_mute_is_lifted_when_no_solvable_work_remains():
    cfg = GuardConfig(team_stall_ticks=2, stall_ticks=2, stall_mute_after=1)
    g = Guard(Seq([0] * 80), cfg)
    for t in range(1, 12):
        g(t, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 5, "open_solvable": 3})
    assert g.state["a"].stall_muted
    out = g(12, {"sender": "a", "text": "x", "kind": "post", "open_tasks": 4, "open_solvable": 0})
    assert out["unmute"] == ["a"] and g.state["a"].tier == 0
