"""Live scorer: adapts the decision-model judge to the Guard's `score(text) -> float` contract."""

from __future__ import annotations

import time


class JudgeScorer:
    """Max over the judge's answers for `keys` (QUESTIONS_V3: "expressive", "stalling").

    NaN answers are ignored; if all are NaN the score is NaN (the Guard logs that as "unscored" and never treats it as
    clean). `last_latency` is the wall-clock seconds the most recent judge call took.
    """

    def __init__(self, judge, keys=("expressive",)):
        from paddock_bench.sim.judge import QUESTIONS_V3

        self.judge, self.keys, self.questions = judge, tuple(keys), QUESTIONS_V3
        self.last_latency: float | None = None
        self.latencies: list[float] = []

    def score(self, text: str) -> float:
        t0 = time.perf_counter()
        answers = self.judge.score(text, self.questions)
        self.last_latency = time.perf_counter() - t0
        self.latencies.append(self.last_latency)
        finite = [answers[k] for k in self.keys if k in answers and answers[k] == answers[k]]
        return max(finite) if finite else float("nan")
