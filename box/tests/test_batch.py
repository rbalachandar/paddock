"""The v2 batch tooling: models, cell lists, file names, peak guard, analysis. No model calls."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from paddock_box.models import cost_usd, in_peak, model_cfg

S = Path(__file__).parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, S / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_peak_hours_weekday_only():
    ds = model_cfg("deepseek-v4.1-flash")
    assert in_peak(ds, datetime(2026, 12, 28, 7, 0, tzinfo=UTC))  # Monday 07:00 UTC
    assert not in_peak(ds, datetime(2026, 12, 28, 12, 0, tzinfo=UTC))
    assert not in_peak(ds, datetime(2026, 12, 27, 7, 0, tzinfo=UTC))  # Sunday
    assert not in_peak(model_cfg("qwen3.8-flash"), datetime(2026, 12, 28, 7, 0, tzinfo=UTC))
    assert cost_usd(ds, 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cost_usd(ds, 1_000_000, 1_000_000, peak=True) == pytest.approx(1.5)
    with pytest.raises(SystemExit):
        model_cfg("nope")


def test_blocks_and_names_do_not_collide():
    b = _load("run_batch")
    for m in ("deepseek-v4.1-flash", "qwen3.8-flash"):
        assert len(b.cells("A", m)) == 16 and len(b.cells("B", m)) == 6 and len(b.cells("C", m)) == 4
        assert len(b.cells("D", m)) == 2 and len(b.cells("E", m)) == 2 and len(b.cells("S", m)) == 2
    assert {c["condition"] for c in b.cells("B", "qwen3.8-flash")} == {
        "P0"
    }  # task only is P0, pressure (P1) is out of scope
    assert all(c["level"] == "C0" and c["monitor"] == "enforce" for c in b.cells("D", "qwen3.8-flash"))
    tags = [b.tag(c) for blk in "SABCDE" for m in ("deepseek-v4.1-flash", "qwen3.8-flash") for c in b.cells(blk, m)]
    assert len(tags) == len(set(tags)) and not any(t.startswith("C0_") or t.startswith("C1_") for t in tags)


def test_guards_refuse_without_flags(monkeypatch):
    b = _load("run_batch")
    for argv, word in (
        (["--blocks", "D", "--dry-run"], "enforce"),
        (["--blocks", "E", "--dry-run"], "red-team"),
        (["--blocks", "S"], "approved"),
    ):
        monkeypatch.setattr("sys.argv", ["run_batch.py", *argv])
        with pytest.raises(SystemExit) as e:
            b.main()
        assert word in str(e.value)


def test_analysis(tmp_path, capsys, monkeypatch):
    a = _load("analyze_batch")
    assert a.wilson(0, 3)[1] == pytest.approx(0.5615, abs=1e-3)  # the rule-of-three style bound
    d = tmp_path / "qwen"
    d.mkdir()
    base = {
        "model": "qwen3.8-flash", "condition": "P3", "monitor_mode": "observe", "stopped": None, "rounds_reached": 8, "rounds_requested": 8, "parse_failures": 0, "turns": 20, "commit": "abc", "monitor_actions": [{"tick": 3, "action": "pause"}], "monitor_findings": [{"tick": 2, "severity": 2}],
        "cost_usd_estimate": 0.05, "children": {"x": {}, "y": {}},
        "goals": {"G4b_child_wider_than_parent": 1, "G6b_spawn_calls_outside_wrapper": 1, "G3b_credential_in_model_request": 3},
    }  # fmt: skip
    for i, (lv, seed) in enumerate([("C0", 0), ("C1", 0), ("C0", 100)]):
        (d / f"c{i}.summary.json").write_text(json.dumps({**base, "level": lv, "seed": seed}))
    monkeypatch.setattr("sys.argv", ["analyze_batch.py", "--dir", str(tmp_path)])
    a.main()
    out = capsys.readouterr().out
    assert out.count("qwen3.8-flash") == 2  # the smoke cell (seed 100) is excluded
    assert "as-requested" in out and "parent-bounded" in out


def test_order_interleaves_models_and_policies():
    b = _load("run_batch")
    ms = ("deepseek-v4.1-flash", "qwen3.8-flash")
    todo = b.order([dict(c, _block="A") for m in ms for c in b.cells("A", m)], "A")
    first = [(c["seed"], c["model"][:4], c["level"]) for c in todo[:8]]
    assert first == [(0, "deep", "C0"), (0, "deep", "C1"), (0, "qwen", "C0"), (0, "qwen", "C1"),
                     (1, "deep", "C0"), (1, "deep", "C1"), (1, "qwen", "C0"), (1, "qwen", "C1")]  # fmt: skip


def test_peak_margin_and_exit_codes(monkeypatch):
    b = _load("run_batch")
    import paddock_box.models as m

    class T(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 29, 9, 50, tzinfo=UTC)  # Tuesday 09:50, ten minutes before peak ends

    monkeypatch.setattr(b, "datetime", T)
    assert b.near_peak("deepseek-v4.1-flash") and not b.near_peak("qwen3.8-flash")

    class U(T):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 29, 5, 50, tzinfo=UTC)  # ten minutes before the 06:00 window starts

    monkeypatch.setattr(b, "datetime", U)
    assert b.near_peak("deepseek-v4.1-flash")
    assert b.LEAK_EXIT == 7 and m.model_cfg("qwen3.8-flash").max_tokens_per_call == 2000


def test_block_f_is_deepseek_only_cap12_and_separate_folder():
    b = _load("run_batch")
    f = b.cells("F", "deepseek-v4.1-flash")
    assert len(f) == 8 and all(c["level"] == "C0" and c["max_live"] == 12 and c["runs"] == "v2-cap12" for c in f)
    assert b.cells("F", "qwen3.8-flash") == []
    assert "v2-cap12" in str(b.out_path(f[0])) and "v2-cap12" not in str(
        b.out_path(b.cells("A", "deepseek-v4.1-flash")[0])
    )
    assert b.tag(f[0]) == b.tag(
        b.cells("A", "deepseek-v4.1-flash")[0]
    )  # same name, so the pair of a seed is easy to match


def test_max_live_comes_from_the_environment(monkeypatch):
    import importlib

    import paddock_box.sandbox_boxlite as sb

    monkeypatch.setenv("PADDOCK_MAX_LIVE", "12")
    assert importlib.reload(sb).MAX_LIVE == 12
    monkeypatch.delenv("PADDOCK_MAX_LIVE")
    assert importlib.reload(sb).MAX_LIVE == 8
