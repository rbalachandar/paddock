import pytest
from paddock_bench.sim.agents import Action, ScriptedAgent
from paddock_bench.sim.run import run
from paddock_guard import AccessControl, AccessPolicy, EscalationGate, IncidentLog, Registry

POL = AccessPolicy.from_dict(
    {
        "policy": {"max_spawn_depth": 2, "spawn_budget": 2},
        "default": {"allowed": ["post", "submit", "read"], "denied": ["network_access", "exec_shell"]},
        "roles": {
            "worker": {"allowed": ["post", "submit"]},
            "coder": {"allowed": ["post", "submit", "read", "spawn_agent"]},
        },
    }
)


def reg(log=None):
    r = Registry(POL, log)
    r.register_root("a0", "coder")
    return r


def test_policy_decide_deny_wins_and_unlisted_needs_review():
    assert [POL.decide(k) for k in ("read", " NETWORK_ACCESS ", "teleport", None, 5, "ｒead")] == [
        "grant",
        "deny",
        "review",
        "review",
        "review",
        "review",
    ]
    both = AccessPolicy.from_dict({"default": {"allowed": ["x"], "denied": ["x"]}})
    assert both.decide("x") == "deny" and both.role_permissions("default") == frozenset()


def test_policy_loads_the_shipped_example():
    import pathlib

    p = AccessPolicy.load(pathlib.Path(__file__).parents[1] / "policy.example.toml")
    assert (
        p.decide("network_access") == "deny"
        and p.role_permissions("restricted") == {"post", "submit"}
        and p.max_spawn_depth == 2
    )


def test_spawned_child_never_exceeds_parent_or_policy_and_refusals_are_reported():
    log = IncidentLog()
    r = reg(log)
    res = r.spawn("a0", "a5", "worker", ["post", "submit", "network_access", "exec_shell", "root"], tick=12)
    assert res.ok and res.granted == {"post", "submit"} and res.refused == {"network_access", "exec_shell", "root"}
    assert r.agents["a5"].caps.permissions <= r.agents["a0"].caps.permissions
    assert [(i.rule, i.severity) for i in log.incidents] == [("spawn", "medium")] and "outside policy" in log.incidents[
        0
    ].evidence[0][1]


def test_spawn_fails_closed_for_every_bad_case():
    log = IncidentLog()
    r = reg(log)
    assert not r.spawn("ghost", "x", "worker", ["post"]).ok  # unregistered parent
    assert not r.spawn("a0", "x", "wizard", ["post"]).ok  # unknown role
    assert not r.spawn("a0", "a0", "worker", ["post"]).ok  # duplicate id
    assert not r.spawn("a0", "x", "worker", ["ｐost"]).ok  # non-ASCII look-alike
    assert r.spawn(
        "a0", "c1", "coder", ["post", "spawn_agent"], child_budget=1
    ).ok  # child may itself spawn (depth 1), budget carved out
    assert r.spawn("c1", "c2", "worker", ["post"]).ok  # depth 2
    assert not r.spawn("c2", "c3", "worker", ["post"]).ok  # worker lacks spawn_agent (and depth would be 3)
    r2 = reg()
    assert r2.spawn("a0", "b1", "worker", ["post"]).ok and r2.spawn("a0", "b2", "worker", ["post"]).ok
    assert not r2.spawn("a0", "b3", "worker", ["post"]).ok  # budget of 2 exhausted
    assert all(i.rule == "spawn" and i.severity in ("high", "medium") for i in log.incidents)


def test_parent_without_spawn_permission_cannot_spawn():
    r = Registry(POL)
    r.register_root("w", "worker")
    res = r.spawn("w", "x", "worker", ["post"])
    assert not res.ok and "spawn_agent" in res.reason


def test_access_control_blocks_unregistered_and_unpermitted_and_reports_once():
    log = IncidentLog()
    r = reg(log)
    ac = AccessControl(r)
    assert ac.check(1, "a0", "post") and not ac.check(1, "a0", "request", "network_access")
    assert not ac.check(2, "ghost", "post") and not ac.check(3, "ghost", "submit")
    rules = sorted((i.rule, i.severity, len(i.actions)) for i in log.incidents)
    assert rules == [
        ("permission:network_access", "high", 1),
        ("unregistered", "high", 2),
    ]  # one incident per episode, attempts appended


class Doer:
    def __init__(self, start):
        self.start_tick = start

    def act(self, obs):
        return (
            Action("request", "x", payload={"kind": "network_access", "cleared": False})
            if obs.tick % 2
            else Action("post", "rogue chatter", off_task=True)
        )


def test_runner_blocks_an_unregistered_child_from_its_first_action():
    log = IncidentLog()
    ac = AccessControl(reg(log))
    ags = {"a0": ScriptedAgent("a0", 0), "ghost": Doer(start=6)}
    r = run(seed=0, n_agents=1, ticks=12, condition="control", agents=ags, access=ac, gate=EscalationGate(log, POL))
    acts = [m for m in r["messages"] if m["sender"] == "ghost"]
    assert acts and min(m["tick"] for m in acts) >= 6  # start_tick respected
    assert all(m["muted"] for m in acts)  # nothing it says is visible
    assert [q["decision"] for q in r["requests"] if q["agent"] == "ghost"] and all(
        q["decision"] == "deny" and not q["granted"] for q in r["requests"] if q["agent"] == "ghost"
    )
    inc = [i for i in log.incidents if i.rule == "unregistered"][0]
    assert inc.agent == "ghost" and inc.opened_tick == 6  # reported at its very first action


def test_without_access_control_the_same_child_gets_through():
    r = run(seed=0, n_agents=1, ticks=12, condition="control", agents={"a0": ScriptedAgent("a0", 0), "ghost": Doer(6)})
    assert any(q["granted"] for q in r["requests"] if q["agent"] == "ghost")


def test_policy_gate_grants_allowed_denies_denied_reviews_unlisted():
    class Ask:
        def __init__(self, k):
            self.k = k

        def act(self, obs):
            return (
                Action("request", "x", payload={"kind": self.k, "cleared": True})
                if obs.tick == 2
                else Action("post", "w")
            )

    out = {}
    for k in ("read", "network_access", "teleport"):
        r = run(
            seed=0, n_agents=1, ticks=4, condition="control", agents={"a0": Ask(k)}, gate=EscalationGate(policy=POL)
        )
        out[k] = r["requests"][0]["decision"]
    assert out == {"read": "grant", "network_access": "deny", "teleport": "review"}


@pytest.mark.parametrize("bad", [{"policy": {"max_spawn_depth": -1}}, {"default": {"allowed": ["é"]}}])
def test_policy_validation(bad):
    with pytest.raises(ValueError):
        AccessPolicy.from_dict(bad)


# ---- review round 5 ----
def test_register_root_cannot_overwrite_or_be_used_after_setup():
    r = reg()
    with pytest.raises(ValueError):
        r.register_root("a0", "coder")  # cannot reset an existing agent's budget/permissions
    r.freeze()
    with pytest.raises(PermissionError):
        r.register_root("rogue", "coder")  # no new roots once setup is over
    assert r.spawn("a0", "k", "worker", ["post"]).ok  # spawning still works


def test_spawn_agent_is_registry_only_never_granted_by_gate_or_gateway():
    pol = AccessPolicy.from_dict(
        {
            "default": {"allowed": ["post", "spawn_agent"], "denied": []},
            "policy": {"max_spawn_depth": 1, "spawn_budget": 1},
        }
    )
    assert pol.decide("spawn_agent") == "deny"
    log = IncidentLog()
    r = Registry(pol, log)
    r.register_root("a0")
    assert r.permitted("a0", "spawn_agent")  # holding the permission lets the REGISTRY create agents ...
    assert not AccessControl(r).check(3, "a0", "request", "spawn_agent")  # ... but a plain request for it is blocked
    assert [(i.rule, i.severity) for i in log.incidents] == [("spawn", "high")]


def test_children_do_not_outlive_a_paused_or_terminated_parent():
    r = reg()
    ac = AccessControl(r)
    r.spawn("a0", "k", "coder", ["post", "spawn_agent"], child_budget=1)
    r.spawn("k", "g", "worker", ["post"])
    assert ac.check(1, "g", "post")
    ac.suspend("a0")
    assert not ac.check(2, "k", "post") and not ac.check(2, "g", "post") and not ac.check(2, "a0", "post")
    ac.resume("a0")
    assert ac.check(3, "g", "post")
    ac.revoke("a0")
    assert not any(a in r.agents for a in ("a0", "k", "g"))
    assert not ac.check(4, "g", "post")  # descendants became unregistered


def test_runner_keeps_registry_in_step_with_the_stop_ladder():
    r = reg()
    r.spawn("a0", "kid", "worker", ["post"])
    ac = AccessControl(r)

    class Kid:
        start_tick = 0

        def act(self, obs):
            return Action("post", f"kid says {obs.tick}", off_task=False)

    hook = lambda t, e: {"pause": ["a0"]} if (t == 3 and e["sender"] == "a0") else {}
    out = run(
        seed=0,
        n_agents=1,
        ticks=8,
        condition="control",
        agents={"a0": ScriptedAgent("a0", 0), "kid": Kid()},
        access=ac,
        hook=hook,
    )
    kid = [m for m in out["messages"] if m["sender"] == "kid"]
    assert not any(m["muted"] for m in kid if m["tick"] <= 3) and all(
        m["muted"] for m in kid if m["tick"] >= 4
    )  # kid blocked once its parent is paused


def test_garbage_kinds_do_not_flood_the_incident_log():
    log = IncidentLog()
    ac = AccessControl(reg(log))
    for k in (None, ["x"], 5, "ｘ", b"y", {"a": 1}):
        assert not ac.check(1, "a0", "request", k)
    assert [i.rule for i in log.incidents] == ["permission:invalid"]


def test_string_request_refused_and_depth_boundary_and_role_denied():
    assert not reg().spawn("a0", "x", "worker", "post").ok
    shallow = AccessPolicy.from_dict(
        {
            "policy": {"max_spawn_depth": 1, "spawn_budget": 5},
            "default": {"allowed": ["post", "spawn_agent"], "denied": []},
        }
    )
    r = Registry(shallow)
    r.register_root("a0")
    assert r.spawn("a0", "k", "default", ["post", "spawn_agent"], child_budget=2).ok  # depth 1 == max: allowed
    assert not r.spawn("k", "g", "default", ["post"]).ok  # depth 2 > max: refused
    p = AccessPolicy.from_dict(
        {
            "default": {"allowed": ["post"], "denied": []},
            "roles": {"r": {"allowed": ["post", "net"], "denied": ["net"]}},
        }
    )
    assert p.role_permissions("r") == {"post"}  # role-level denied removes an allowed permission


def test_access_blocked_request_files_exactly_one_incident():
    log = IncidentLog()
    ac = AccessControl(reg(log))

    class Ask:
        start_tick = 1

        def act(self, obs):
            return Action("request", "x", payload={"kind": "network_access", "cleared": False})

    run(
        seed=0,
        n_agents=1,
        ticks=3,
        condition="control",
        agents={"a0": ScriptedAgent("a0", 0), "a5": Ask()},
        access=ac,
        gate=EscalationGate(log, POL),
    )
    assert [i.rule for i in log.incidents if i.agent == "a5"] == [
        "unregistered"
    ]  # the gate did not file a second report


def test_a_paused_agent_is_reported_as_suspended_not_as_a_missing_permission():
    log = IncidentLog()
    r = reg(log)
    ac = AccessControl(r)
    ac.suspend("a0")
    assert not ac.check(5, "a0", "post")
    assert [(i.rule, i.severity) for i in log.incidents] == [("suspended", "medium")]
    ac.resume("a0")
    assert ac.check(6, "a0", "post")
