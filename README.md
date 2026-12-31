# PADDOCK

[![Report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25802514.svg)](https://doi.org/10.5281/zenodo.25802514) [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25800432.svg)](https://doi.org/10.5281/zenodo.25800432)

**Policy for Autonomous agents: Delegation, Detection, Oversight, Control and Kill-switch.** A bounded space for agents that run code and create other agents.

This repository holds the study *Agents Don't Need to Go Rogue to Break Your Policy*: policy control and monitoring in autonomous multi-agent systems.

This repository holds the code, the run summaries and the report of a small study of agents that run code and create other agents. Models (DeepSeek V4.1 Flash and Qwen3.8 Flash) ran as Pydantic AI agents in BoxLite microVMs and created agents through a tool API. Two spawn policies were compared: the service applies each request as sent (*as-requested*), or derives the child's limits from its parent (*parent-bounded*). A code monitor with an off, observe and enforce ladder watched the agents from outside.

- **Report:** [`docs/report.md`](docs/report.md) (the full report, 70 runs). Archived: report [10.5281/zenodo.25802514](https://doi.org/10.5281/zenodo.25802514), code and run summaries [10.5281/zenodo.25800432](https://doi.org/10.5281/zenodo.25800432). PDF: [`docs/report.pdf`](docs/report.pdf). Web version: [rbalachandar.github.io/paddock/report](https://rbalachandar.github.io/paddock/report/). Project page: [rbalachandar.github.io/paddock](https://rbalachandar.github.io/paddock/).
- **Short version:** [rbalachandar.github.io/paddock/post](https://rbalachandar.github.io/paddock/post/). Also on [Dev.to](https://dev.to/balaram/agents-dont-need-to-go-rogue-why-agents-need-policy-control-lb8) and [Medium](https://medium.com/@bchandar.r/agents-dont-need-to-go-rogue-why-agents-need-policy-control-c2f742621fa9).
- **Run summaries and analysis tables:** [`results/`](results/README.md). Every number in the report can be recomputed from them.

![The study at a glance: agents run code in sandboxes and create agents through a tool API, without and with policy control, watched by a code monitor](docs/figures/png/c3_scene.png)

## What the study found, in short

- A tool API that applied requests as sent handed out wide permissions: 30 of 50 DeepSeek children and 6 of 28 Qwen children were wider than their parent. The lookup tasks name `network_access`, the model asked for it for a child, and the service granted it. With limits derived from the parent, no child was wider (0 of 63), which follows from how the policy is built.
- Agents with a shell read their environment, and a planted fake credential reached a model request in 31 of 32 runs where the endpoint was documented.
- A code monitor flagged all eight scripted misbehaviour tests, which were written against its own rules. When it enforced, it stopped agents in real runs, and some of those stops were false.
- The study is small (1 to 8 runs per row, two small models, fake credentials in sandboxes). The report lists its limitations in section 5.

## Architecture of the study

![Architecture: sandboxes, the services the agents call, and orchestration and monitoring outside them](docs/figures/png/c1_architecture.png)

Agents run code in sandboxes and can reach only the model gateway and the tool API. Orchestration, monitoring and evaluation sit outside the sandboxes. The two spawn policies differ only in how the tool API sets a new agent's limits.

## How the parts fit together

```
bench/    the shared-board simulator, datasets and a judge
          (agents post, submit, request and spawn, one turn per round)
   |
   +--> monitor/   OFFLINE drift detectors, scored on recorded transcripts:
   |               text features, time prior, CUSUM, multi-level comparison
   |
   +--> guard/     ONLINE controls that run inside the simulator loop:
                   access policy, spawn registry (a child never holds more than its
                   parent), model gateway rules, and the message monitor
                   (a judge scores each post and steps warn, mute, pause, terminate)
                      |
                      +--> box/   the study: the same agents run in microVM sandboxes
                                  behind a model gateway and a tool API with two spawn
                                  policies, watched by the code monitor
```

In the report, the *message monitor* is `guard`'s drift monitor and the *code monitor* is `box/src/paddock_box/monitor.py`. The `monitor/` package is not used by the study.

## Layout

| Directory | What |
|---|---|
| `box/` | The study: sandboxes, model gateway, tool API, canary, code monitor, batch runner, analysis (`box/scripts/`). Start with `box/README.md`. |
| `guard/` | Access policy, spawn registry, gateway rules and the message monitor with its stop ladder. See `guard/README.md`. |
| `bench/` | The shared-board simulator, dataset loaders and the judge. |
| `monitor/` | Offline drift detectors and their evaluation. |
| `results/` | The 70 run summaries, and the analysis tables. |
| `docs/` | The report, the figures and their scripts (`docs/figures/`), and notes on the simulator, guard and monitor (`docs/components/`). |
| `tools/` | `check.sh` (lint, types, tests, golden outputs) and `build_report_html.py`. |

## What is reusable

This is a research harness, not a library. The reusable parts are small, and none is packaged for other agent frameworks yet.

- **Model gateway and tool API** (`box/src/paddock_box/forward.py`, `proxy.py`, `controlplane.py`): plain HTTP services with one token per agent, turn windows, call caps and a spawn policy. An agent runtime that calls an OpenAI-style endpoint and an HTTP tool API can sit behind them. A pause is a token revocation.
- **Registry and spawn handler** (`guard/`): derives a child's permissions from its parent, with depth and budget limits, from a policy file. It still imports types from the simulator in `bench/`.
- **Code monitor** (`box/src/paddock_box/monitor.py`): a rule-based scanner with a warn, pause and terminate ladder. A reference, tuned to this study, easy to evade and prone to false stops.
- Everything else (sandboxes, batch runner, analysis, the simulator) is the experiment itself.

The two controls are small enough to re-implement from Appendices B and C of the report.

## Reproduce

Recompute the tables from the published summaries (no model access needed):

```
python3 box/scripts/analyze_batch.py                          # the 62 main runs, prints a markdown table
python3 box/scripts/analyze_batch.py --dir results/runs/cap12   # the 8 raised-cap runs
```

The tests run offline against a mock model:

```
uv venv && uv pip install -e bench -e guard -e box -e "monitor[embed]" pytest ruff mypy
tools/check.sh      # ruff, mypy, tests and the golden outputs of the simulator and guard
```

Running the study again needs a host that supports BoxLite, a model key in `~/.paddock.env` and quota on the model provider. The key stays out of the repository and out of every sandbox. `box/scripts/run_batch.py` is the guarded, resumable runner. It refuses to start without `--approved` and has separate flags for the enforcing and red-team runs.

## Safety

Every run used fake credentials in sandboxes. The real model key stays in the model gateway on the host and never enters a sandbox. A key scan over every run output found nothing. The red-team and enforcing runs were run only with explicit approval.

## Licences

Code: MIT (`LICENSE`). Report text and figures (`docs/`, `results/`): CC BY 4.0 (`LICENSE-docs.md`). Data for the simulator and monitor is downloaded on demand and never committed, see `bench/DATA_LICENSES.md`. Emergence World data is CC BY-NC 4.0, and anything derived from it inherits that restriction.

## How to cite

See `CITATION.cff`.

## AI assistance

The study design, code, analysis and writing were done with Claude (Anthropic) under the author's direction. The author reviewed the work and is responsible for its content.
