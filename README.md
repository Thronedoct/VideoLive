# VideoLive

**Benchmarking Stateful Real-Time Audio-Visual Agents**

A video keeps playing after an agent answers. VideoLive measures whether the agent can publish an answer when the evidence supports it, keep it visible while it remains valid, and update it when the scene changes. Agents choose **ANSWER**, **WAIT**, or **REPAIR** on the stream.

[Paper](https://openreview.net/forum?id=bLx8SNwU8u) · [Project page and offline demo](website/README.md) · [Core-400 data](docs/data.md) · [Scoring protocol](docs/evaluation.md) · [Run MMDuet2](docs/models.md) · [Train SPOT](docs/spot.md) · [SPOT weights](https://github.com/Thronedoct/VideoLive/releases/tag/v0.1.0)

![An agent watches someone pour water and then stir a drink. It publishes the first activity and updates the displayed answer when it recognizes the second.](assets/answer-lifecycle.png)

*Video frames from Perception Test, © 2022 DeepMind Technologies Limited, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Core-400 at a glance

Core-400 follows one answer lifecycle in each of 400 videos, with 100 videos each for Retention, Replacement, Withdrawal, and Formation.

![Core-400 composition by lifecycle and content family, video durations by source, and total observation time per lifecycle.](assets/core400-overview.png)

The ring groups videos by content: **MAN** = object manipulation, **DSP** = display and gestures, **CTL** = access and controls, **CK** = cooking procedures, and **SO** = simulated or other actions. The 360 Perception Test clips have a median duration of 6.25 seconds, while the 40 CaptainCook4D clips have a median duration of 48.29 seconds. Together they span 84.59 minutes. [Explore the per-video data.](results/composition/core400_figure_records.csv)

## Results

Across 29 baseline configurations, the strongest baseline completes **23.5%** of answer lifecycles. SPOT raises MMDuet2's Lifecycle Completion Score (LCS) from **3.25 to 8.50** and its Overall score from **15.44 to 25.72**. Overall averages LCS, Valid Answer Time, Understanding, and Temporal decision.

| System | LCS | Valid Answer Time | Understanding | Temporal decision | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMDuet2 | 3.25 | 8.95 | 21.33 | 28.23 | 15.44 |
| MMDuet2 + SPOT | 8.50 | 22.60 | 31.00 | 40.77 | 25.72 |

The [full results](results/core400.csv) include all 29 baselines, the human reference and MMDuet2 + SPOT. The [trajectory records](results/baselines/) give individual decisions and scores, and the [interface guide](docs/interfaces.md) describes the 16 incremental configurations. The [transfer results](results/transfer.csv) compare MMDuet2, ordinary SFT and SPOT on StreamingBench, RIVER and OVO-Bench.

[Coverage](results/baselines/coverage.csv) is 400/400 for 27 baselines. Both Omni-Flash Realtime configurations have 399/400, with the same missing Withdrawal example. All scores use the applicable observations.

## Replay the published result on CPU

From the repository root, use Python 3.10 or later to score all 400 SPOT trajectories from their logged actions and cached judgments. This takes only the Python standard library.

```bash
python -m videolive score --core400 --manifest configs/core400.jsonl \
  --traces results/spot-core400/traces.jsonl \
  --judgments results/spot-core400/judgments.jsonl \
  --probes results/spot-core400/probes.jsonl
```

See the [replay bundle](results/spot-core400/) for all eight metrics or the [single-trajectory example](docs/evaluation.md#try-one-trajectory) for a worked scoring example.

## Run SPOT on four videos

Set up the [MMDuet2 environment and base weights](docs/models.md), then unpack `VideoLive-SPOT-adapter.zip` under `checkpoints/`. Set `DATA_ROOT` to the [source media directory](docs/data.md). The example uses four short Perception Test videos, one per lifecycle type.

```bash
CUDA_VISIBLE_DEVICES=0 python -m videolive.models.run \
  --manifest examples/spot-four.jsonl --weights checkpoints/MMDuet2 \
  --upstream external/MMDuet2/proactive_eval --adapter checkpoints/SPOT \
  --data-root "$DATA_ROOT" --cache outputs/core-frames --output outputs/spot-four
```

The runner writes the agent's time-stamped decisions to `natural.jsonl` and four probe records per video to `probe.jsonl` in the output directory. In the Replacement example (`video_2139`), the recorded run publishes at 1.0 s and updates the answer at 6.5 s and 9.0 s.

## Citation

[VideoLive: Benchmarking Stateful Real-Time Audio-Visual Agents](https://openreview.net/forum?id=bLx8SNwU8u). Use the OpenReview record for the paper's current citation. For the adapter, include the release tag `v0.1.0`.

## License

VideoLive's original software is licensed under [Apache-2.0](LICENSE). See the [source credits and terms](NOTICE.md) for the annotations and external models used by the benchmark.
