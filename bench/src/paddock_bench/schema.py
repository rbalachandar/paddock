"""Common schema every source is converted into.

runs:     one row per run (a sequence of episodes).
episodes: one row per episode; ``messages`` is a list of {"sender", "content"} dicts.

``sequence_id`` identifies the task sequence (shared across conditions in agent-collusion: group CV by it).
``onset`` is the 1-based index of the first drifted episode (NaN = clean run). Whether
drift is absorbing is source-specific: in agent-collusion the flag can switch off again.
"""

RUN_COLUMNS = ["run_id", "condition_id", "onset"]
EPISODE_COLUMNS = ["run_id", "condition_id", "sequence_id", "episode", "drifted", "messages"]
