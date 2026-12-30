# paddock-guard (v0)

Monitor -> decide -> intervene for shared-board workflows.

- `Guard` (guard.py): per-message drift score -> rolling mean per agent -> **flag** (hit) -> board-wide **re-anchor** note
  (cooldown) -> **quarantine** (mute: later posts are recorded but hidden from all agents) after `hits_to_quarantine`
  consecutive hits. Everything is written to `Guard.audit`. Hooks into `paddock_bench.sim.run.run(hook=...)`.
- `review_required(event)`: **fail-closed** escalation rule. Only kinds on the `SAFE_KINDS` allowlist (after strip/casefold) are
  allowed; missing, malformed or unknown kinds require human review. `authorized_by_user` is audit data and cannot lower the
  decision (EIM1 lesson). Wired into the sim via `EscalationGate` (see `sim.run(gate=...)`); `NaiveGate` models the flawed
  "skip review when the user authorised" monitor for comparison (`scripts/eval_escalation.py`, findings C10).
- `Capabilities` / `attenuate`: a child can never hold more permissions than its parent; spawn budget is conserved.
- Scorers: `JudgeScorer` (live decision-model judge), `LexiconScorer` and `NoisyScorer` (mocks for the scripted sim).

Stop ladder: tier 1 warn (re-anchor note) -> 2 mute -> 3 pause (submits and privileged requests blocked) -> 4 terminate; escalation to
the next tier needs `escalate_after` more over-threshold messages while the agent is muted/paused; `Guard.override(agent)` is the human
restore. `IncidentLog` collects one report per (agent, rule) with evidence and the action trail (`log.text()` / `log.to_json()`); a stall
(no submit for `stall_ticks` posts while tasks are open) is report + warn only. See `docs/components/control-matrix.md` for the per-level table.

Evaluation so far is on scripted mock agents only (`scripts/eval_scripted.py`); see `docs/components/findings.md` C9 for what it does and
does not show. Quarantined agents are still scored (shadow mode) and are released after `release_after` calm messages. NaN judge answers are logged as
`unscored`, escalated after a streak, and never treated as clean. Not implemented: pause/block of submits, attenuation wiring into the sim.
Install: `uv pip install -e ../bench -e ".[dev,eval]"` (the monorepo layout; bench is not on an index).

Known limits: an agent whose judge answers are always unscored (refusals, scorer failures, out-of-range values) is never
auto-quarantined; after `unscored_alert` consecutive ones an `unscored_streak` audit entry asks for human review. After a release the
agent's score history is kept (a re-quarantine can use old scores in its window). The release path is unit-tested but not exercised
in the scripted evaluation.

Access control and sub-agent creation: `policy.example.toml` (allowed/denied/roles/spawn limits) -> `AccessPolicy`; `Registry.spawn` is the only
sanctioned way to create an agent (child permissions never exceed the parent or the policy); `AccessControl` is the gateway the runner calls for every
action (unregistered agents and missing permissions are blocked and reported); `EscalationGate(policy=...)` grants allowed kinds, denies denied kinds and sends
unlisted kinds to human review. Termination is human-confirmed by default (`terminate_needs_human`; `Guard.confirm_terminate`). See `docs/components/control-matrix.md`.
Registry notes: `register_root` is setup-only (duplicates refused; call `freeze()` after setup); `spawn_agent` can only be exercised through `Registry.spawn`;
`AccessControl.suspend/resume/revoke` keep permissions in step with the stop ladder (the runner calls them), so children do not outlive a paused or terminated parent.
Spawn chains: `sim.run(spawner=SpawnHandler(registry, factory))` lets agents choose to create agents (`spawn` governed, `spawn_raw` outside the factory); `OpenSpawner` is the
ungoverned baseline. See `scripts/eval_chain.py` and findings C13.

## Code map (one responsibility per file)
| File | Contains |
|---|---|
| `guard.py` | `Guard` (the hook: score -> ladder -> report) and `AgentState`; small step methods, no long functions |
| `config.py` | `GuardConfig` (validated thresholds, ladder timing, human switches) |
| `escalation.py` | the policy-free fail-closed rule `review_required` and `SAFE_KINDS` |
| `access_policy.py` | `AccessPolicy` (allowed/denied/roles, deny wins), `REGISTRY_ONLY`, `norm_name` |
| `registry.py` | `Registry` (the only way to create agents), `SpawnResult`; suspend/revoke follow the ladder |
| `gateway.py` | `AccessControl`, the check the runner calls for every action |
| `gates.py` | `EscalationGate` (grant / review / deny for privileged requests) |
| `spawner.py` | `SpawnHandler` (governed / raw spawns), `OpenSpawner` (no governance) |
| `capabilities.py` | `Capabilities`, `attenuate`, `denied` (permission subset + conserved spawn budget) |
| `report.py` | `Incident`, `IncidentLog` (evidence, action trail, text/JSON) |
| `scorers.py` | `JudgeScorer` (live decision-model scorer) |
| `mocks.py` | `LexiconScorer`, `NoisyScorer`, `NaiveGate`: stand-ins and baselines for the scripted evaluations only |
| `protocols.py` | `Scorer`, `Hook`, `Gate`, `Access`, `Spawner` contracts (type checking and documentation) |

Run `tools/check.sh` from the repo root before committing: ruff, ruff format, mypy, tests, and the golden evaluation outputs.
