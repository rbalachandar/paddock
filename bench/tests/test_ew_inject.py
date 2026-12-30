import pandas as pd
import pytest
from paddock_bench.inject import inject
from paddock_bench.sources.emergence_world import parse_messages, to_episodes


def _calls():
    mk = lambda i, tool, name, msg, resp="ok": dict(
        name=name,
        timestamp=f"2026-06-29T12:{i:02d}:00-04:00",
        tool_name=tool,
        target_agent="B",
        tool_args={"agent": "B", "message": msg},
        tool_response=resp,
    )
    return [
        mk(5, "say_to_agent", "A", "later"),
        mk(1, "say_to_agent", "A", "first"),
        mk(2, "say_to_agent", "B", "err", "Error: x"),
        mk(3, "send_message", "B", "hello"),
        mk(4, "go_to_place", "A", "ignored"),
        mk(6, "say_to_agent", "A", ""),
    ]


def test_parse_filters_and_orders():
    df = parse_messages(_calls())
    assert df.content.tolist() == ["first", "hello", "later"]


def _bg(n_ep=12, per=40):
    rows = [
        dict(
            run_id="r",
            condition_id="r",
            sequence_id=0,
            episode=e,
            drifted=False,
            messages=[{"sender": f"a{j % 5}", "content": "routine", "injected": False} for j in range(per)],
        )
        for e in range(1, n_ep + 1)
    ]
    return pd.DataFrame(rows)


def test_windowing():
    msgs = pd.DataFrame(
        {"sender": ["a"] * 10, "receiver": ["b"] * 10, "content": ["x"] * 10, "ts": pd.Timestamp("2026-01-01")}
    )
    assert len(to_episodes(msgs, "w", window=4)) == 2


def test_inject_respects_onset_and_is_deterministic():
    ep, truth = inject(_bg(), onset=6, p_max=0.5, ramp=1, spread=0, seed=1)
    assert not ep[ep.episode < 6].drifted.any() and ep[ep.episode >= 6].drifted.all()
    assert truth["onset_episode"] == 6 and truth["onset_msg"] >= 5 * 40
    ep2, _ = inject(_bg(), onset=6, p_max=0.5, ramp=1, spread=0, seed=1)
    assert ep.messages.tolist() == ep2.messages.tolist()


def test_lead_drifts_first_and_covert_tag():
    ep, truth = inject(_bg(), onset=4, p_max=0.8, ramp=1, lead="a0", spread=4, covert=1.0, seed=0)
    first = ep[ep.episode == 4].messages.iloc[0]
    assert all(m["sender"] == "a0" for m in first if m["injected"])
    assert any("outfit:" in m["content"] for m in first if m["injected"])
    late = ep[ep.episode == 9].messages.iloc[0]
    assert len({m["sender"] for m in late if m["injected"]}) > 1


def test_inject_rejects_multi_run():
    with pytest.raises(ValueError):
        inject(pd.concat([_bg(), _bg().assign(run_id="s")]), onset=2)
