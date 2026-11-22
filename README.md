# VideoLive

**Benchmarking Stateful Real-Time Audio-Visual Agents**

A video keeps playing after an agent answers. VideoLive measures whether the agent can publish an answer when the evidence supports it, keep it visible while it remains valid, and update it when the scene changes. Agents choose **ANSWER**, **WAIT**, or **REPAIR** on the stream.

[Core-400 data](docs/data.md) · [Scoring protocol](docs/evaluation.md) · [Run MMDuet2](docs/models.md) · [Train SPOT](docs/spot.md)

![An agent watches someone pour water and then stir a drink. It publishes the first activity and updates the displayed answer when it recognizes the second.](assets/answer-lifecycle.png)

*Video frames from Perception Test, © 2022 DeepMind Technologies Limited, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

We provide the Core-400 benchmark and scorer, evaluation records for 29 baseline configurations, and code to run MMDuet2 and train its SPOT adapter.

## Replay the published result on CPU

From the repository root, use Python 3.10 or later to score all 400 SPOT trajectories from their logged actions and cached judgments. This takes only the Python standard library.

```bash
python -m videolive score --core400 --manifest configs/core400.jsonl \
  --traces results/spot-core400/traces.jsonl \
  --judgments results/spot-core400/judgments.jsonl \
  --probes results/spot-core400/probes.jsonl
```

The replay gives a **Lifecycle Completion Score (LCS) of 8.50** and an **Overall score of 25.72**. See the [replay bundle](results/spot-core400/) for all eight metrics or the [single-trajectory example](docs/evaluation.md#try-one-trajectory) for a worked scoring example.

## Run SPOT on four videos

Set up the [MMDuet2 environment and base weights](docs/models.md), then unpack `VideoLive-SPOT-adapter.zip` under `checkpoints/`. Set `DATA_ROOT` to the [source media directory](docs/data.md). The example uses four short Perception Test videos, one per lifecycle type.

```bash
CUDA_VISIBLE_DEVICES=0 python -m videolive.models.run \
  --manifest examples/spot-four.jsonl --weights checkpoints/MMDuet2 \
  --upstream external/MMDuet2/proactive_eval --adapter checkpoints/SPOT \
  --data-root "$DATA_ROOT" --cache outputs/core-frames --output outputs/spot-four
```

The runner writes the agent's time-stamped decisions to `natural.jsonl` and four probe records per video to `probe.jsonl` in the output directory. In the Replacement example (`video_2139`), the recorded run publishes at 1.0 s and updates the answer at 6.5 s and 9.0 s.

## Core-400

Core-400 follows one answer lifecycle in each of 400 distinct videos, with 100 each for Retention, Replacement, Withdrawal and Formation. The [data behind Figure 3](results/composition/) give the content family and duration of each video.

Across the 29 baseline configurations, the highest LCS is 23.50. Training MMDuet2 with SPOT raises its LCS from 3.25 to 8.50. Overall averages LCS, Valid Answer Time, Understanding, and Temporal decision.

| System | LCS | Valid Answer Time | Temporal decision | Overall |
| --- | ---: | ---: | ---: | ---: |
| MMDuet2 | 3.25 | 8.95 | 28.23 | 15.44 |
| MMDuet2 + SPOT | 8.50 | 22.60 | 40.77 | 25.72 |

The [full results](results/core400.csv) include all 29 baselines, the human reference and MMDuet2 + SPOT. The [trajectory records](results/baselines/) give individual decisions and scores, and the [interface guide](docs/interfaces.md) describes the 16 incremental configurations. The [transfer results](results/transfer.csv) compare MMDuet2, ordinary SFT and SPOT on StreamingBench, RIVER and OVO-Bench.

## License

VideoLive's original software is licensed under [Apache-2.0](LICENSE). See the [source credits and terms](NOTICE.md) for the annotations and external models used by the benchmark.
