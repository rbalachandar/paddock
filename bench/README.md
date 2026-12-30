# paddock-bench

Datasets and loaders for evaluating monitors that detect **goal drift** in multi-agent LLM systems.
Motivated by OpenAI's preliminary report on EIM1 (slow goal drift on a shared message board; the
privilege-escalation monitor deferred to "the user asked for it").

Status: loaders for SALT-NLP/agent-collusion. Drift-injection generator over Emergence World traffic: planned.

```
uv venv && uv pip install -e ".[dev]"
paddock-bench download      # ~3 MB into data/agent_collusion (gitignored)
pytest
```

Common schema: see `src/paddock_bench/schema.py`. Limits and licenses: `DATA_LICENSES.md`, `CLAUDE.md`.
Companion repo: `paddock-monitor`.
