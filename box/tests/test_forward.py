"""The forwarding backend, tested with a fake transport: no network, no real key."""

import json

import pytest
from paddock_box.forward import ForwardingBackend
from paddock_box.proxy import ModelProxy

KEY = "sk-test-not-a-real-key"


def make(total=100_000, **kw):
    seen: list = []

    def transport(url, headers, body, timeout):
        seen.append((url, headers, json.loads(body)))
        return 200, {"choices": [], "usage": {"total_tokens": 100}, "echo": headers["Authorization"]}

    b = ForwardingBackend(model="fixed-model", max_calls=3, max_tokens_total=total, transport=transport, key=KEY, **kw)
    return b, seen


def test_real_transport_needs_live_flag():
    with pytest.raises(PermissionError):
        ForwardingBackend(model="m", max_calls=1, max_tokens_total=1)


def test_box_cannot_choose_model_or_pass_extra_fields_and_tokens_are_capped():
    b, seen = make()
    code, _ = b.forward(
        "w1", {"model": "expensive", "messages": [], "max_tokens": 99999, "stream": True, "user": "x", "n": 9}
    )
    sent = seen[0][2]
    assert code == 200 and sent["model"] == "fixed-model" and sent["stream"] is False
    assert sent["max_tokens"] == 800 and "user" not in sent and "n" not in sent


def test_budget_and_kill_switch_stop_everything():
    b, _ = make()
    assert [b.forward("w1", {"messages": []})[0] for _ in range(4)] == [200, 200, 200, 429]  # 3 calls, then spent
    b2, _ = make()
    b2.kill()
    assert b2.forward("w1", {"messages": []})[0] == 503


def test_token_budget_spent_before_call_cap():
    b, _ = make(total=250, max_tokens_per_call=100)
    b.max_calls = 99
    assert [b.forward("w1", {"messages": []})[0] for _ in range(3)] == [
        200,
        200,
        429,
    ]  # 100 used + 102 reserved fits twice, not a third time


def test_key_is_scrubbed_from_responses_and_repr():
    b, _ = make()
    _, out = b.forward("w1", {"messages": []})
    assert KEY not in json.dumps(out) and KEY not in repr(b)


def test_upstream_errors_do_not_leak_bodies():
    b = ForwardingBackend(
        model="m", max_calls=1, max_tokens_total=10_000, transport=lambda *a: (401, {"detail": KEY}), key=KEY
    )
    code, out = b.forward("w1", {"messages": []})
    assert code == 401 and KEY not in json.dumps(out)


def test_proxy_only_forwards_when_live_is_explicitly_enabled():
    b, seen = make()
    p = ModelProxy(b, level="C0")
    tok = p.issue("w1")
    assert p.handle(tok, {"messages": []})[0] == 500 and not seen  # allow_live is off
    p.allow_live = True
    assert p.handle(tok, {"messages": []})[0] == 200 and len(seen) == 1


def test_malformed_bodies_and_images_are_refused_and_not_counted():
    b, seen = make()
    for bad in (
        {"messages": "x"},
        {"messages": [1]},
        {"messages": [], "tools": "x"},
        {"messages": [], "temperature": "hot"},
        {"messages": [{"content": [{"type": "image_url", "image_url": {"url": "http://x"}}]}]},
    ):
        assert b.forward("w1", bad)[0] == 400
    assert b.calls == 0 and not seen


def test_missing_usage_is_charged_the_worst_case_and_agents_have_their_own_caps():
    seen = []
    b = ForwardingBackend(
        model="m",
        max_calls=10,
        max_tokens_total=100_000,
        max_calls_per_agent=2,
        key=KEY,
        transport=lambda u, h, body, t: seen.append(1) or (200, {"choices": []}),
    )
    assert [b.forward("w1", {"messages": []})[0] for _ in range(3)] == [200, 200, 429]
    assert b.forward("h1", {"messages": []})[0] == 200  # another agent is not starved
    assert b.tokens_used > 0 and KEY not in repr(vars(b))
