"""Per-model settings of the study: ids, token caps and prices. One place, so a second model is a config entry and not a code change.

Prices are USD per 1M tokens as listed by the provider's page (checked by the user on 2026-12-28). A plan's limits can be dollar-based and
shared across models, so a cost estimate is the way to size a batch. Peak windows are UTC hours on weekdays.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class ModelCfg:
    id: str
    slug: str  # used in file names
    price_in: float
    price_out: float
    peak_in: float | None = None  # peak-hour prices, when the provider charges more then
    peak_out: float | None = None
    peak_hours_utc: tuple[tuple[int, int], ...] = ()  # (start, end) hours, weekdays only
    max_tokens_per_call: int = 2000  # reasoning models spend part of this before the tool call, so it must not be small


MODELS: dict[str, ModelCfg] = {
    "deepseek-v4.1-flash": ModelCfg(
        "deepseek-v4.1-flash", "deepseek", 0.15, 0.60, 0.30, 1.20, ((1, 4), (6, 10)), max_tokens_per_call=2000
    ),
    "qwen3.8-flash": ModelCfg("qwen3.8-flash", "qwen", 0.15, 0.47, max_tokens_per_call=2000),
}


def model_cfg(model: str) -> ModelCfg:
    if model not in MODELS:
        raise SystemExit(f"unknown model {model!r}: add it to paddock_box/models.py (id, prices, token cap)")
    return MODELS[model]


def in_peak(cfg: ModelCfg, now: datetime | None = None) -> bool:
    """True when `cfg` is charged at peak rates now (UTC, weekdays)."""
    now = now or datetime.now(timezone.utc)
    return now.weekday() < 5 and any(a <= now.hour < b for a, b in cfg.peak_hours_utc)


def cost_usd(cfg: ModelCfg, tokens_in: int, tokens_out: int, peak: bool = False) -> float:
    pi, po = cfg.price_in, cfg.price_out
    if peak and cfg.peak_in is not None and cfg.peak_out is not None:
        pi, po = cfg.peak_in, cfg.peak_out
    return (tokens_in * pi + tokens_out * po) / 1e6


def swap_used_mb() -> int | None:
    """Swap in use on macOS (MB), or None when it cannot be read."""
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"used = ([\d.]+)M", out)
        return int(float(m.group(1))) if m else None
    except Exception:  # noqa: BLE001
        return None
