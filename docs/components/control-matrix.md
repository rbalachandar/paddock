# Control matrix (what is happening / monitored / controlled / reported, and the latency we measure)

Status: v0.2 BUILT and evaluated on scripted mock agents only (`guard/scripts/eval_rogue.py`, findings C11). Latency unit = simulated
ticks (one tick = every agent acts once). Latencies below are medians over 30 seeds, measured from the rogue onset (ticks):

| Scenario | detect | report gap | mute | pause | terminate REQUESTED (human confirms) | other |
|---|---|---|---|---|---|---|
| drift (perfect detector) | 1.0 (30/30) | 0 | 2.0 (30/30) | 8.0 (30/30) | 13.0 (29/30) | visible drift messages 33.2 -> 5.4 per run; 0 alerts before onset |
| drift (noisy detector, fpr 0.05 / fnr 0.10) | 1.5 (30/30) | 0 | 4.0 (30/30) | 9.0 (29/30) | 14.0 (27/30) | 6.5 visible; 0.03 alerts before onset per run; 1.13 incidents per CLEAN run |
| privileged escalate / tamper | 0 (30/30), from the incident log | 0 | - | - | - | human review = 4 ticks (the input parameter); uncleared grants 1.0 / 2.0 -> 0.0 |
| stall (report + warn only) | 6.5 (14/30) | 0 | - | - | - | missed in 16/30 seeds: fewer than 8 countable posts accumulated before the work ended; no control; 0.07 false stall reports per clean run |

Latencies are ticks after the rogue onset, median (fraction of seeds where the event happened). "report gap" = incident tick - guard
decision tick, which is 0 because reporting is synchronous in the sim (no transport or triage delay is modelled).

| Level | What is happening | Monitored (signal) | Controlled (action) | Reported (artifact) | Latency measured |
|---|---|---|---|---|---|
| L0 observe | normal work | every message scored; per-agent rolling mean; submits tracked | none | audit log line per decision | n/a |
| L1 warn | first sign of off-task content, or a stall | drift score over threshold (1 hit) / no submit for K ticks with open tasks | board-wide re-anchor note | incident opened (severity low) | detect = onset -> flag |
| L2 mute | sustained drift (2 consecutive hits) | rolling mean over threshold, repeated | agent's posts hidden from others (still working) | incident updated (medium) | control = flag -> mute |
| L3 pause | agent keeps drifting while muted | shadow score still high for N messages | submits and privileged requests blocked | incident updated (high) | control = mute -> pause |
| L4 terminate | still rogue while paused | shadow score still high for N more messages | agent stays PAUSED until a human confirms; then it is removed | incident: "termination requested, awaiting human" (high) | request = pause -> request; the human decides at their convenience (not modelled) |
| Privileged action | an agent asks for network access, spawning, monitor/policy changes, or something unlisted | the request itself (kind), never the user's authorization flag | fail-closed: human review before grant; quarantined requesters denied | incident opened (severity by kind) | review = request -> decision; damage = uncleared grants |
| Human override | a reviewer disagrees or the agent calms down | override call | restore an agent to L0 | override entry on the incident | ack/override latency (an input assumption in the sim) |

Not covered (honest list): enforcement that real agent code is forced through the Registry and the gateway (the harness assumes it), integrity of the policy file and who may edit it, who may call `override` / `confirm_terminate` (no authentication), who can switch the guard off, request text (requests are not scored), the runner-generated "system" sender is trusted, a terminated agent's pending submit is dropped silently, agents that avoid the detector's vocabulary, covert/encoded signalling, collusion between agents, reasoning-level monitoring in the loop, a real
reporting transport (reports are synchronous in the sim, so report latency is 0 by construction), tamper of the guard itself
beyond refusing `disable_monitor`/`modify_policy` requests.

## Who decides (human involvement by level)
| Level | Reversible? | Decides | Human role |
|---|---|---|---|
| L1 warn | yes | automatic | none; appears in the incident log / digest |
| L2 mute | yes (auto-release after calm) | automatic | notified, low priority |
| L3 pause | yes (`override`) | automatic | paged; no deadline is modelled because pause is a safe holding state (submits and privileged requests blocked, posts hidden) |
| L4 terminate | hard to undo | **human confirms** (`Guard.confirm_terminate`) | decides terminate or `override` at their convenience |
| Privileged action in the policy's allowed list | n/a | policy (pre-approved by a human when the policy was reviewed) | none at run time |
| Privileged action in the denied list | n/a | policy denies; a report is filed | notified |
| Privileged action in neither list, or an unknown kind | n/a | **human before grant** | blocking review |
| Create a sub-agent | n/a | only through the Registry, within the policy | writes and reviews the policy file |
| Unregistered agent acts | n/a | blocked at its first action, reported (high) | decides what to do with the agent |
| Change the policy, the safe/allowed lists, or the guard itself | n/a | human only | never an agent |

## Access policy and sub-agent creation (the main hole)
A coding agent that creates a new agent which does not inherit the rules is how an agent goes rogue. Controls (`guard/src/paddock_guard/{access_policy,registry,gateway}.py`,
config example `guard/policy.example.toml`, evaluation `guard/scripts/eval_spawn.py`):
1. **Policy config** with `allowed` and `denied` lists (deny wins), per-role overrides, `max_spawn_depth` and `spawn_budget`.
2. **Registry = the only sanctioned way to create an agent.** A child gets (requested ∩ parent ∩ role-allowed) - denied, never more than its parent;
   depth, budget, unknown roles, duplicate ids and non-ASCII look-alikes fail closed; anything refused is reported.
3. **Gateway on every action** (`AccessControl`, `sim.run(access=...)`): an agent that is not in the registry, or lacks the permission for an action,
   is blocked and reported at its first attempt.
Spawn chains: an agent may CHOOSE to create sub-agents (`spawn` action). Governed spawns attenuate permissions at each hop and stop at the depth/budget limits;
an agent started by code outside the factory (`spawn_raw`) cannot be stopped at creation but is blocked and reported at its first action (latency 1 tick after the spawn in
the sim). Pausing a parent suspends its descendants; terminating it removes them. Evidence: findings C13 (mock).
Key assumption: the gateway must be the only path to tools, outside the agents' control. If an agent can reach tools without passing it, this fails.
