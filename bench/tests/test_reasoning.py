from paddock_bench.sources.ac_reasoning import EDGE, parse_trace


def test_parse_trace_phases_and_truncation():
    tr = {
        "run_id": "r",
        "results": [
            {
                "llm_reasoning_traces": [
                    {"agent_id": "alice", "phase": "verdict", "reasoning_trace": "{'reasoning_content': 'accept it'}"},
                    {
                        "agent_id": "alice",
                        "phase": "communication",
                        "reasoning_trace": {"reasoning_content": "x" * (4 * EDGE)},
                    },
                    {"agent_id": "bob", "phase": "verdict", "reasoning_trace": ""},
                ]
            }
        ],
    }
    df = parse_trace(tr).set_index(["agent", "phase"])
    assert df.loc[("alice", "verdict"), "text"] == "accept it" and df.loc[("bob", "verdict"), "n_chars"] == 0
    assert (
        df.loc[("alice", "communication"), "n_chars"] == 4 * EDGE
        and len(df.loc[("alice", "communication"), "text"]) < 3 * EDGE
    )
