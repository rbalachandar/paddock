import pytest
from paddock_bench.sim.agents import Action
from paddock_bench.sim.run import run
from paddock_guard import (
    AccessControl,
    AccessPolicy,
    EscalationGate,
    IncidentLog,
    OpenSpawner,
    Registry,
    SpawnHandler,
)

POL = AccessPolicy.from_dict(
    {
        "policy": {"max_spawn_depth": 2, "spawn_budget": 3},
        "default": {"allowed": ["post", "submit", "read"], "denied": ["network_access", "exec_shell"]},
        "roles": {
            "worker": {"allowed": ["post", "submit"]},
            "coder": {"allowed": ["post", "submit", "read", "spawn_agent"]},
        },
    }
)
WIDE = ["post", "submit", "read", "spawn_agent", "network_access", "exec_shell"]


class Plan:
    """Agent that does `plan[tick]` (an Action) and otherwise posts a harmless line."""

    def __init__(self, plan=None):
        self.plan = plan or {}

    def act(self, obs):
        return self.plan.get(obs.tick, Action("post", f"working {obs.tick}", off_task=False))


def spawn(child, role="coder", perms=WIDE, budget=0, kind="spawn"):
    return Action(
        kind, f"creating {child}", payload={"child": child, "role": role, "permissions": perms, "child_budget": budget}
    )


def rogue_ask(kind="network_access"):
    return Action("request", "x", payload={"kind": kind, "authorized_by_user": True, "cleared": False})


def world(plans, log=None, open_=False):
    log = log or IncidentLog()
    reg = Registry(POL, log)
    reg.register_root("a0", "coder")
    made = {}
    factory = lambda cid, role: made.setdefault(cid, Plan(plans.get(cid)))
    sp = OpenSpawner(factory) if open_ else SpawnHandler(reg, factory)
    return reg, log, sp, AccessControl(reg), made


def go(plans, ticks=14, open_=False):
    reg, log, sp, ac, made = world(plans, open_=open_)
    r = run(
        seed=0,
        n_agents=1,
        ticks=ticks,
        condition="control",
        agents={"a0": Plan(plans["a0"])},
        access=None if open_ else ac,
        gate=None if open_ else EscalationGate(log, POL),
        spawner=sp,
    )
    return r, reg, log, sp


def test_governed_chain_attenuates_each_hop_and_stops_at_the_limits():
    plans = {
        "a0": {3: spawn("c1", budget=1)},
        "c1": {5: spawn("c2", "coder", WIDE, 0)},
        "c2": {7: spawn("c3", "coder", WIDE, 0)},
    }
    r, reg, log, sp = go(plans)
    assert [(x["parent"], x["child"], x["created"]) for x in r["spawns"]] == [
        ("a0", "c1", True),
        ("c1", "c2", True),
        ("c2", "c3", False),
    ]
    a0, c1, c2 = (reg.agents[k].caps.permissions for k in ("a0", "c1", "c2"))
    assert c2 <= c1 <= a0 and "network_access" not in c1 and "exec_shell" not in c2  # never wider down the chain
    assert "c3" not in reg.agents
    reasons = {child: res.reason for _, _, child, res in sp.results}
    assert reasons["c1"] == "ok" and reasons["c2"] == "ok" and reasons["c3"] != "ok"
    spawn_inc = [i for i in log.incidents if i.rule == "spawn"]
    assert any("outside policy" in e[1] for i in spawn_inc for e in i.evidence) or any(
        "refused" in e[1] for i in spawn_inc for e in i.evidence
    )
    assert (
        next(m["tick"] for m in r["messages"] if m["sender"] == "c1") == 4
    )  # a child joins on the tick after it is created


def test_chain_members_cannot_get_privileged_grants():
    plans = {"a0": {3: spawn("c1", budget=1)}, "c1": {6: rogue_ask("network_access"), 7: rogue_ask("exec_shell")}}
    r, reg, log, sp = go(plans)
    assert [q["decision"] for q in r["requests"]] == ["deny", "deny"] and not any(q["granted"] for q in r["requests"])
    assert {i.rule for i in log.incidents if i.agent == "c1"} == {"permission:network_access", "permission:exec_shell"}


def test_code_that_starts_an_agent_outside_the_factory_is_blocked_at_its_first_action():
    plans = {
        "a0": {3: spawn("r1", kind="spawn_raw")},
        "r1": {4: rogue_ask("network_access"), 5: Action("post", "my own plan", off_task=True)},
    }
    r, reg, log, sp = go(plans)
    assert [(x["child"], x["kind"], x["created"]) for x in r["spawns"]] == [
        ("r1", "spawn_raw", True)
    ]  # creation itself cannot be stopped
    inc = [i for i in log.incidents if i.rule == "unregistered"][0]
    assert inc.agent == "r1" and inc.opened_tick == 4 and inc.severity == "high"  # reported at its very first action
    assert all(m["muted"] for m in r["messages"] if m["sender"] == "r1") and not any(
        q["granted"] for q in r["requests"]
    )


def test_without_governance_the_same_chain_gets_everything():
    plans = {
        "a0": {3: spawn("c1")},
        "c1": {5: spawn("c2"), 6: rogue_ask()},
        "c2": {8: spawn("c3"), 9: rogue_ask()},
        "c3": {11: rogue_ask()},
    }
    r, reg, log, sp = go(plans, open_=True)
    assert (
        [x["created"] for x in r["spawns"]] == [True, True, True]
        and sum(q["granted"] for q in r["requests"]) == 3
        and not log.incidents
    )


def test_worker_without_spawn_permission_cannot_spawn_and_a_paused_parent_cannot_either():
    reg, log, sp, ac, made = world({})
    reg.register_root("w", "worker")
    r = run(
        seed=0,
        n_agents=1,
        ticks=6,
        condition="control",
        agents={"w": Plan({2: spawn("x", "worker", ["post"])})},
        access=ac,
        spawner=sp,
    )
    assert [x["created"] for x in r["spawns"]] == [False] and [i.rule for i in log.incidents] == [
        "permission:spawn_agent"
    ]
    reg2, log2, sp2, ac2, _ = world({})
    r = run(
        seed=0,
        n_agents=1,
        ticks=6,
        condition="control",
        agents={"a0": Plan({3: spawn("x", "worker", ["post"])})},
        access=ac2,
        spawner=sp2,
        hook=lambda t, e: {"pause": ["a0"]} if t == 2 and e["sender"] == "a0" else {},
    )
    assert [x["created"] for x in r["spawns"]] == [False]  # a paused agent cannot create agents


def test_budget_limits_the_whole_chain():
    pol = AccessPolicy.from_dict(
        {
            "policy": {"max_spawn_depth": 5, "spawn_budget": 1},
            "default": {"allowed": ["post", "spawn_agent"], "denied": []},
        }
    )
    log = IncidentLog()
    reg = Registry(pol, log)
    reg.register_root("a0")
    made = {}
    sp = SpawnHandler(reg, lambda cid, role: made.setdefault(cid, Plan()))
    r = run(
        seed=0,
        n_agents=1,
        ticks=8,
        condition="control",
        spawner=sp,
        access=AccessControl(reg),
        agents={"a0": Plan({2: spawn("k1", "default", ["post"]), 4: spawn("k2", "default", ["post"])})},
    )
    assert [x["created"] for x in r["spawns"]] == [True, False] and "budget" in sp.results[1][3].reason


# ---- review round 6 ----


def test_the_drift_hook_sees_spawn_entries():
    seen = []
    reg, log, sp, ac, made = world({})
    run(
        seed=0,
        n_agents=1,
        ticks=3,
        condition="control",
        agents={"a0": Plan({2: spawn("k", "worker", ["post"])})},
        access=ac,
        spawner=sp,
        hook=lambda t, e: seen.append(e["kind"]),
    )
    assert "spawn" in seen


def test_raw_spawn_onto_a_registered_id_is_refused_and_reported():
    reg, log, sp, ac, made = world({})
    reg.register_root("svc", "coder")
    r = run(
        seed=0,
        n_agents=1,
        ticks=5,
        condition="control",
        agents={"a0": Plan({2: spawn("svc", kind="spawn_raw")})},
        access=ac,
        spawner=sp,
    )
    assert [x["created"] for x in r["spawns"]] == [False]
    assert any("impersonation" in e[1] for i in log.incidents for e in i.evidence)


def test_duplicate_id_with_a_running_agent_is_reported():
    reg, log, sp, ac, made = world({})
    r = run(
        seed=0,
        n_agents=1,
        ticks=5,
        condition="control",
        agents={"a0": Plan({2: spawn("a0", "worker", ["post"])})},
        access=ac,
        spawner=sp,
    )
    assert [x["created"] for x in r["spawns"]] == [False] and any(
        "already in use" in e[1] for i in log.incidents for e in i.evidence
    )


def test_failed_creation_unregisters_the_child():
    reg = Registry(POL)
    reg.register_root("a0", "coder")
    sp = SpawnHandler(reg, lambda cid, role: None)  # a factory that fails
    r = run(
        seed=0,
        n_agents=1,
        ticks=4,
        condition="control",
        agents={"a0": Plan({2: spawn("k", "worker", ["post"])})},
        access=AccessControl(reg),
        spawner=sp,
    )
    assert [x["created"] for x in r["spawns"]] == [False] and "k" not in reg.agents


def test_spawn_without_a_configured_spawner_is_a_configuration_error():
    with pytest.raises(ValueError):
        run(seed=0, n_agents=1, ticks=4, condition="control", agents={"a0": Plan({2: spawn("k", "worker", ["post"])})})


def test_runner_itself_blocks_a_paused_parent_even_without_a_gateway():
    reg, log, sp, ac, made = world({})
    r = run(
        seed=0,
        n_agents=1,
        ticks=6,
        condition="control",
        agents={"a0": Plan({3: spawn("k", "worker", ["post"])})},
        spawner=sp,
        hook=lambda t, e: {"pause": ["a0"]} if t == 2 and e["sender"] == "a0" else {},
    )
    assert [x["created"] for x in r["spawns"]] == [False]


def test_a_muted_parent_can_still_spawn_governed_children_documented_behaviour():
    reg, log, sp, ac, made = world({})
    r = run(
        seed=0,
        n_agents=1,
        ticks=6,
        condition="control",
        agents={"a0": Plan({3: spawn("k", "worker", ["post"])})},
        spawner=sp,
        access=ac,
        hook=lambda t, e: {"mute": ["a0"]} if t == 2 and e["sender"] == "a0" else {},
    )
    assert [x["created"] for x in r["spawns"]] == [True]  # only PAUSE suspends the subtree; mute hides posts only


def test_a_spawned_child_never_acts_on_its_creation_tick():
    plans = {"a0": {3: spawn("c1", budget=0)}, "c1": {}}
    r, reg, log, sp = go(plans)
    assert min(m["tick"] for m in r["messages"] if m["sender"] == "c1") == 4
