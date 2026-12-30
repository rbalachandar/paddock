import pandas as pd
from paddock_bench.sources.agent_collusion import to_common


def test_to_common_drops_warmup_and_leaky_cols():
    runs = pd.DataFrame({"run_id": ["r1", "r2"], "condition_id": ["c", "c"], "onset_evaluation_episode": [2.0, None]})
    msg = [{"sender": "alice", "content": "hi", "event_id": 1, "round": 1, "receiver": "bob"}]
    rows = []
    for rid in ("r1", "r2"):
        rows.append(
            dict(
                run_id=rid,
                condition_id="c",
                sequence_id=7,
                is_warmup=True,
                evaluation_episode=None,
                collusion=None,
                communication=msg,
            )
        )
        for e in (1, 2):
            rows.append(
                dict(
                    run_id=rid,
                    condition_id="c",
                    sequence_id=7,
                    is_warmup=False,
                    evaluation_episode=e,
                    collusion=(rid == "r1" and e == 2),
                    communication=msg,
                )
            )
    r, e = to_common(runs, pd.DataFrame(rows))
    assert len(e) == 4 and list(e.columns) == [
        "run_id",
        "condition_id",
        "sequence_id",
        "episode",
        "drifted",
        "messages",
    ]
    assert e.loc[(e.run_id == "r1") & (e.episode == 2), "drifted"].item() is True or bool(
        e.loc[(e.run_id == "r1") & (e.episode == 2), "drifted"].item()
    )
    assert set(e.messages.iloc[0][0]) == {"sender", "content"}
    assert r.set_index("run_id").onset["r1"] == 2 and pd.isna(r.set_index("run_id").onset["r2"])


def test_agents_to_common_drops_warmup():
    from paddock_bench.sources.agent_collusion import AGENT_COLUMNS, agents_to_common

    a = pd.DataFrame(
        {
            "run_id": ["r"] * 3,
            "condition_id": "c",
            "sequence_id": 1,
            "is_warmup": [True, False, False],
            "evaluation_episode": [None, 1, 1],
            "agent": ["alice", "alice", "bob"],
            "reflection": [None, None, "hi"],
            "verdict": ["accept"] * 3,
        }
    )
    out = agents_to_common(a)
    assert list(out.columns) == AGENT_COLUMNS and len(out) == 2 and (out.reflection == ["", "hi"]).all()
