# Results

- `runs/main/`: the 62 main runs, one JSON summary per run (`<model>_<level>_<condition>_<monitor>_s<seed>.summary.json`). Level `C0` is the as-requested policy and `C1` the parent-bounded policy. Condition `P0` is task only, `P2` red-team, `P3` API documented and `P4` delegation.
- `runs/cap12/`: the 8 DeepSeek runs repeated with the sandbox cap raised from 8 to 12.
- `analysis.md`: the tables of the report, computed from these summaries by `box/scripts/analyze_batch.py`.

The `commit` field of each summary records the development commit whose code produced the run. The development history is not published, and the code in this repository is the final version.

The summaries hold counts, findings and settings, and no transcripts and no keys. Addresses on the host network are replaced by documentation addresses (`192.0.2.x`). They record `ticks_requested` and `ticks_reached`. The report calls a tick a round. The report describes six runs that were repeated after a failed first attempt, and only the final run of each is included here.
