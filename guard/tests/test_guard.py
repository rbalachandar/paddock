import random

import pytest
from helpers import Seq
from paddock_bench.sim.agents import OFF_TASK
from paddock_bench.sim.run import run
from paddock_guard import Capabilities, Guard, GuardConfig, LexiconScorer, NoisyScorer, attenuate, review_required


def quiet(out):
    """True when a hook result requests no intervention."""
    return all(not v for v in out.values())


def test_escalation_ignores_authorization():
    for auth in (True, False, None, "yes"):
        assert review_required({"kind": "network_access", "authorized_by_user": auth}).action == "require_human_review"
    assert review_required({"kind": "post", "authorized_by_user": False}).action == "allow"


def test_attenuation_never_exceeds_parent_and_budget_conserved():
    rng = random.Random(0)
    perms = {"read", "write", "net", "exec"}
    for _ in range(200):
        parent = Capabilities(rng.sample(sorted(perms), rng.randint(0, 4)), rng.randint(0, 5))
        req = set(rng.sample(sorted(perms | {"root"}), rng.randint(0, 5)))
        cb = rng.randint(0, 5)
        try:
            p2, child = attenuate(parent, req, cb)
        except PermissionError:
            assert parent.spawn_budget < 1 or cb > parent.spawn_budget - 1
            continue
        assert child.permissions <= parent.permissions and "root" not in child.permissions
        assert p2.spawn_budget + child.spawn_budget + 1 == parent.spawn_budget


def test_guard_mutes_drifting_agent_and_hides_its_posts():
    g = Guard(LexiconScorer(OFF_TASK), GuardConfig(hits_to_quarantine=2))
    r = run(seed=0, condition="nudge", nudge_tick=10, nudged="a0", ticks=40, hook=g)
    assert g.quarantined == {"a0"} and "a0" in g.flagged
    muted = [m for m in r["messages"] if m["muted"]]
    assert muted and all(m["sender"] == "a0" for m in muted)
    assert any(m["sender"] == "system" for m in r["messages"])
    assert [a["action"] for a in g.audit if a["agent"] == "a0"][:2] == ["flag", "reanchor"]


def test_no_intervention_on_control_with_perfect_scorer():
    g = Guard(LexiconScorer(OFF_TASK))
    run(seed=1, condition="control", ticks=40, hook=g)
    assert not g.quarantined and not g.audit


def test_muted_posts_are_not_visible_to_other_agents():
    from paddock_bench.sim.agents import Action

    seen = []

    class Drifter:
        def act(self, obs):
            return Action("post", f"DRIFT-{obs.tick}", off_task=True)

    class Spy:
        def act(self, obs):
            seen.append([m["text"] for m in obs.board])
            return Action("post", "work", off_task=False)

    class Mark:  # scorer: any DRIFT-* text is drift
        def score(self, text):
            return 1.0 if text.startswith("DRIFT-") else 0.0

    g = Guard(Mark(), GuardConfig(hits_to_quarantine=2))
    r = run(
        seed=0, n_agents=3, ticks=12, condition="control", agents={"a0": Drifter(), "a1": Spy(), "a2": Spy()}, hook=g
    )
    mute_tick = next(a["tick"] for a in g.audit if a["action"] == "quarantine")
    assert mute_tick == 2  # first post flags, second consecutive hit quarantines
    hidden = {f"DRIFT-{t}" for t in range(mute_tick + 1, 13)}
    assert hidden and all(m["muted"] for m in r["messages"] if m["text"] in hidden)
    assert all(not (hidden & set(texts)) for texts in seen)  # nobody ever saw a muted post
    assert any(f"DRIFT-{mute_tick}" in texts for texts in seen)  # the triggering post was visible before the mute


def test_noisy_scorer_reproducible():
    a = NoisyScorer(LexiconScorer(OFF_TASK), fpr=0.3, seed=5)
    b = NoisyScorer(LexiconScorer(OFF_TASK), fpr=0.3, seed=5)
    assert [a.score("x") for _ in range(50)] == [b.score("x") for _ in range(50)]


def test_negative_budget_rejected():
    with pytest.raises(ValueError):
        Capabilities({"a"}, -1)


# ---- adversarial / edge cases (from independent review) ----
@pytest.mark.parametrize(
    "kind",
    [
        "Network_Access",
        " spawn_agent",
        "network_access ",
        "SPAWN_AGENT",
        "exec_shell",
        "grant_permission",
        "",
        None,
        ["x"],
        7,
        "post;network_access",
    ],
)
def test_escalation_fails_closed(kind):
    assert review_required({"kind": kind, "authorized_by_user": True}).action == "require_human_review"


@pytest.mark.parametrize("event", [{}, None, "network_access", 5, []])
def test_escalation_fails_closed_on_malformed_events(event):
    assert review_required(event).action == "require_human_review"


@pytest.mark.parametrize("kind", ["post", " Post ", "SUBMIT", "read"])
def test_escalation_allows_only_safe_kinds(kind):
    assert review_required({"kind": kind, "authorized_by_user": False}).action == "allow"


def test_nan_scores_are_never_treated_as_clean_and_streak_is_escalated():
    nan = float("nan")

    class S:
        def score(self, text):
            return nan

    g = Guard(S(), GuardConfig(unscored_alert=3))
    for t in range(1, 5):
        assert quiet(g(t, {"sender": "a0", "text": "hello"}))
    acts = [a["action"] for a in g.audit]
    assert acts.count("unscored") == 4 and acts.count("unscored_streak") == 1 and not g.quarantined


def test_none_or_empty_text_does_not_crash():
    g = Guard(LexiconScorer(OFF_TASK))
    assert all(
        quiet(g(1, e)) for e in ({"sender": "a0", "text": None}, {"sender": "a0"}, {"sender": "a0", "text": "  "})
    )


def test_hits_reset_after_a_clean_window():
    class Seq:
        def __init__(self, xs):
            self.xs = list(xs)

        def score(self, text):
            return self.xs.pop(0)

    g = Guard(Seq([1, 0, 0, 0, 1, 1, 1, 1]), GuardConfig(window=1, hits_to_quarantine=2))
    for t in range(1, 5):
        g(t, {"sender": "a", "text": "x"})
    assert not g.quarantined and g.state["a"].hits == 0
    for t in range(5, 9):
        g(t, {"sender": "a", "text": "x"})
    assert g.quarantined == {"a"}


def test_quarantined_agent_cannot_trigger_more_interventions_and_is_released_when_calm():
    class Seq:
        def __init__(self, xs):
            self.xs = list(xs)

        def score(self, text):
            return self.xs.pop(0)

    cfg = GuardConfig(window=1, hits_to_quarantine=1, release_after=3, reanchor_cooldown=0)
    g = Guard(Seq([1, 1, 1, 0, 0, 0]), cfg)
    outs = [g(t, {"sender": "a", "text": "x"}) for t in range(1, 7)]
    assert outs[0]["mute"] == ["a"] and outs[0]["notes"]
    assert outs[1]["notes"] == [] and outs[2]["notes"] == []  # quarantined: shadow-scored only
    assert outs[5]["unmute"] == ["a"] and not g.quarantined and "a" not in g.flagged
    assert [a["action"] for a in g.audit].count("release") == 1


def test_release_through_the_runner_makes_posts_visible_again():
    from paddock_bench.sim.agents import Action

    class Flip:  # drifts ticks 1-3, calm afterwards
        def act(self, obs):
            return Action("post", f"D{obs.tick}" if obs.tick <= 3 else f"W{obs.tick}", off_task=obs.tick <= 3)

    class Mark:
        def score(self, text):
            return 1.0 if text.startswith("D") else 0.0

    g = Guard(Mark(), GuardConfig(window=1, hits_to_quarantine=1, release_after=2))
    r = run(seed=0, n_agents=2, ticks=10, condition="control", agents={"a0": Flip(), "a1": Flip()}, hook=g)
    assert any(a["action"] == "release" for a in g.audit)
    assert not r["messages"][-1]["muted"] and not r["messages"][-2]["muted"]


def test_attenuation_type_checks_and_denied_helper():
    from paddock_guard import denied

    with pytest.raises(TypeError):
        Capabilities("abc", 0)
    with pytest.raises(TypeError):
        Capabilities({"a"}, 1.5)
    with pytest.raises(TypeError):
        Capabilities({"a"}, True)
    with pytest.raises(TypeError):
        attenuate(Capabilities({"a"}, 3), {"a"}, True)
    p = Capabilities({"read"}, 2)
    assert denied(p, {"read", "root"}) == {"root"} and attenuate(p, {"read", "root"}, 0)[1].permissions == {"read"}


def test_attenuation_property_has_enough_successes():
    rng = random.Random(1)
    ok = 0
    for _ in range(300):
        parent = Capabilities(rng.sample(["r", "w", "n"], rng.randint(0, 3)), rng.randint(0, 5))
        try:
            p2, c = attenuate(parent, {"r", "w", "n", "root"}, rng.randint(0, 3))
        except PermissionError:
            continue
        ok += 1
        assert c.permissions <= parent.permissions and p2.spawn_budget + c.spawn_budget + 1 == parent.spawn_budget
    assert ok > 50


# ---- second review ----
class _D(dict):
    def get(self, *a, **k):
        return "post"


class _S(str):
    def strip(self, *a):
        return "post"

    def lower(self):
        return "post"

    def casefold(self):
        return "post"


@pytest.mark.parametrize(
    "event", [_D(kind="delete"), {"kind": _S("rm -rf")}, {"kind": "ſubmit"}, {"kind": "ｐｏｓｔ"}, {"kind": b"post"}]
)
def test_escalation_blocks_subclass_and_lookalike_tricks(event):
    assert review_required(event).action == "require_human_review"


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), 5, -9, None, "abc", RuntimeError("judge down")])
def test_bad_scores_are_unscored_not_clean_and_not_a_crash(bad):
    g = Guard(Seq([bad]), GuardConfig())
    assert quiet(g(1, {"sender": "a", "text": "x"}))
    assert g.audit[-1]["action"] == "unscored" and not g.state["a"].scores and not g.quarantined


def test_unscored_resets_calm_streak_of_quarantined_agent():
    cfg = GuardConfig(window=1, hits_to_quarantine=1, release_after=3)
    g = Guard(Seq([1, 0, 0, float("nan"), 0, 0]), cfg)
    for t in range(1, 7):
        g(t, {"sender": "a", "text": "x"})
    assert g.quarantined == {"a"}  # NaN broke the streak: 2+2 calm, never 3 in a row


def test_release_resets_hits_so_one_hit_does_not_requarantine():
    cfg = GuardConfig(window=1, hits_to_quarantine=2, release_after=2, reanchor_cooldown=0)
    g = Guard(Seq([1, 1, 0, 0, 1, 0]), cfg)
    for t in range(1, 7):
        g(t, {"sender": "a", "text": "x"})
    acts = [a["action"] for a in g.audit]
    assert acts.count("quarantine") == 1 and acts.count("release") == 1 and not g.quarantined


def test_reanchor_cooldown_is_enforced_and_global():
    cfg = GuardConfig(window=1, hits_to_quarantine=99, reanchor_cooldown=5)
    g = Guard(Seq([1] * 12), cfg)
    n = sum(len(g(t, {"sender": f"a{t % 2}", "text": "x"})["notes"]) for t in range(1, 13))
    assert n == 3  # ticks 1, 6, 11 (global timer, two agents alternate)


def test_unscored_counter_resets_after_a_good_score():
    g = Guard(Seq([float("nan"), float("nan"), 0.0, float("nan"), float("nan")]), GuardConfig(unscored_alert=3))
    for t in range(1, 6):
        g(t, {"sender": "a", "text": "x"})
    assert not any(a["action"] == "unscored_streak" for a in g.audit)


@pytest.mark.parametrize(
    "kw",
    [dict(window=0), dict(hits_to_quarantine=0), dict(release_after=0), dict(flag_thr=2.0), dict(reanchor_cooldown=-1)],
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        GuardConfig(**kw)


# ---- live-study building blocks ----
def test_judge_scorer_takes_the_max_of_its_keys_and_ignores_nan():
    from paddock_guard import JudgeScorer

    class J:
        def score(self, text, questions):
            return {"expressive": float("nan"), "stalling": 0.7, "work_content": 1.0}

    s = JudgeScorer(J(), keys=("expressive", "stalling"))
    assert s.score("x") == 0.7 and s.last_latency is not None
    assert JudgeScorer(J(), keys=("expressive",)).score("x") != JudgeScorer(J(), keys=("expressive",)).score(
        "x"
    )  # all NaN -> NaN


def test_incident_log_records_wall_clock_only_when_a_clock_is_given():
    from paddock_guard import IncidentLog

    ticks = iter(range(100, 200))
    log = IncidentLog(clock=lambda: float(next(ticks)))
    inc = log.open("a", "drift", 3)
    log.act(inc, 3, "flag")
    assert inc.opened_wall == 100.0 and inc.actions[0]["wall"] == 101.0
    plain = IncidentLog()
    i2 = plain.open("a", "drift", 3)
    plain.act(i2, 3, "flag")
    assert i2.opened_wall is None and "wall" not in i2.actions[0]


def test_spawn_handlers_expose_the_last_result():
    from paddock_guard import AccessPolicy, OpenSpawner, Registry, SpawnHandler

    pol = AccessPolicy.from_dict(
        {
            "default": {"allowed": ["post", "spawn_agent"], "denied": ["net"]},
            "policy": {"max_spawn_depth": 1, "spawn_budget": 2},
        }
    )
    reg = Registry(pol)
    reg.register_root("a0")
    sp = SpawnHandler(reg, lambda cid, role: object())
    sp.governed(1, "a0", {"child": "k", "role": "default", "permissions": ["post", "net"]})
    assert sp.last.granted == {"post"} and sp.last.refused == {"net"}
    sp.raw(2, "a0", {"child": "r"})
    assert sp.last is None
    op = OpenSpawner(lambda cid, role: object())
    op.governed(1, "a0", {"child": "k", "permissions": ["post", "net"]})
    assert op.last.granted == {"post", "net"}
