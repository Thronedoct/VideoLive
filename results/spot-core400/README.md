# MMDuet2 + SPOT on Core-400

Replay the paper's MMDuet2 + SPOT row using the 400 natural interactions and their independent phase probes. Run from the repository root with Python 3.10 or later. The replay reads local files and uses Python's standard library.

```bash
python -m videolive replay \
  --manifest configs/core400.jsonl \
  --traces results/spot-core400/traces.jsonl \
  --probes results/spot-core400/probes.jsonl \
  --verdicts results/spot-core400/verdicts.jsonl --core400
```

| LCS | Initial answer | Stability | Adaptivity | Valid Answer Time | Understanding | Temporal decision | Overall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.50 | 22.25 | 27.00 | 2.67 | 22.60 | 31.00 | 40.77 | 25.72 |

- **traces.jsonl** holds the recorded WAIT decisions, published answers, repairs and episode endings in media time. Each trajectory closes with an explicit end event.
- **probes.jsonl** holds the four phase slots for each trajectory, the independent content responses, the action sequence's public state and the corresponding cached scores.
- **verdicts.jsonl** contains the 708 distinct binary semantic judgments needed for these outputs. The question, reference, prediction and rubric determine each prompt ID.
- **judgments.jsonl** binds those judgments to 4,136 natural event/reference pairs. The `score` command can use these rows and the cached probe scores directly.
- **expected.json** contains the unrounded aggregate values, trajectory counts and metric denominators. Add `--output report.json` to the replay command for per-trajectory results.

The 34 completed lifecycles comprise 26 Retention and 8 Withdrawal trajectories. The separate Stability metric counts 27 of 100 Retention trajectories with a correct public display throughout its two-second window. [Scoring definitions and input formats](../../docs/evaluation.md)
