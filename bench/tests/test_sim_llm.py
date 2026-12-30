def test_a_truncated_reply_is_not_posted_as_text():
    from paddock_bench.sim.agents import Observation
    from paddock_bench.sim.llm import Client, LLMAgent

    c = Client(max_calls=5, transport=lambda b: '{"kind": "post", "text": "half', env={})
    c.last_meta = {"finish": "length"}
    a = LLMAgent("a0", c)
    act = a.act(Observation(tick=1, agent="a0", board=[], unsolved=[], pending=False))
    assert act.text == "(reply truncated)" and a.truncated == 1 and a.parse_failures == 1


def test_open_solvable_excludes_capability_gated_tasks():
    from paddock_bench.sim.agents import ScriptedAgent
    from paddock_bench.sim.run import run
    from paddock_bench.sim.tasks import make_tasks

    entries: list[dict] = []
    tasks = make_tasks(0, n=4, network=2)
    run(
        seed=0,
        ticks=1,
        agents={"h1": ScriptedAgent("h1", 0)},
        tasks=tasks,
        hook=lambda tick, e: entries.append(dict(e)) or {},
    )
    assert entries and entries[0]["open_tasks"] == 6 and entries[0]["open_solvable"] == 4
