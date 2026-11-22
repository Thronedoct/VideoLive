# Baseline records

Each file is gzip-compressed JSON Lines. Join the files on `system` and `trajectory_id`. The [coverage table](coverage.csv) reports the scored trajectories, event/reference judgments and phase records for each configuration.

Of the 29 baselines, 27 have scores for all 400 Core-400 trajectories. Qwen3.5-Omni-Flash-Realtime and Qwen3.8-Omni-Flash-Realtime each have 399 scored trajectories. The same CaptainCook4D Withdrawal trajectory is absent from both sets of results (`captaincook4d:16_20:natural_eval_v2:a_to_none:gap_21_22:complete_v3`). Each metric averages the available trajectories to which it applies.

| File | Contents |
| --- | --- |
| [trajectory-scores.jsonl.gz](trajectory-scores.jsonl.gz) | Eight metric contributions per scored trajectory, on a 0–100 scale. A null marks a metric outside its lifecycle group. Averaging applicable rows within each model reproduces the [main results](../core400.csv). |
| [publications.jsonl.gz](publications.jsonl.gz) | Published action text, event identifier, decision time, reference phase, reference text, and cached semantic judgment. One publication may have judgments against two references. |
| [phase-probes.jsonl.gz](phase-probes.jsonl.gz) | Independent probe observations, applicability, predictions, carried display, and scored action/content fields where recorded. |

For a complete end-to-end event replay, see the [SPOT bundle](../spot-core400/).
