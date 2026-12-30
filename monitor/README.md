# paddock-monitor

Reference monitors and evaluation for multi-agent **goal drift** (companion to `paddock-bench`).

Implemented: label-free text features (Alice-Bob similarity, agreement-phrase rate, length), time-only prior,
grouped-CV logistic baseline, onset-episode recall at fixed FPR. Planned: sequential (CUSUM/windowed) monitor,
policy rule "user authorization cannot suppress escalation review", many-agent influence graph.

```
uv venv && uv pip install -e ../paddock-bench -e ".[dev]"
(cd ../paddock-bench && paddock-bench download)   # data lands in paddock-bench/data
pytest && paddock-eval
```
Always read results against the **time-only prior** (episode index alone, AUROC ~0.78 on agent-collusion).
