<!-- paper:start -->
<h1 align="center">VideoLive: Benchmarking Stateful Real-Time Audio-Visual Agents</h1>
<p align="center"><strong>Accepted at ICLR 2027</strong></p>
<p align="center">Jiahang&nbsp;Deng<sup>1</sup>, Peize&nbsp;He<sup>2</sup>, Rui&nbsp;Huang<sup>2</sup>, Lingxiao&nbsp;Jing<sup>2</sup>, Tinghao&nbsp;Wang<sup>2</sup>, Yuxuan&nbsp;Shi<sup>2</sup>, Zhirong&nbsp;Shen<sup>2</sup>, Yiting&nbsp;Shao<sup>2</sup>, Yaosong&nbsp;Du<sup>2</sup>, Lingbei&nbsp;Meng<sup>3,✉</sup></p>
<p align="center"><sup>1</sup> Shanghai Jiao Tong University<br><sup>2</sup> University of Electronic Science and Technology of China<br><sup>3</sup> The Chinese University of Hong Kong, Shenzhen<br><sup>✉</sup> Corresponding author</p>
<!-- paper:end -->

<p align="center">
  <a href="https://openreview.net/forum?id=bLx8SNwU8u">Paper</a> ·
  <a href="https://thronedoct.github.io/VideoLive/">Project page &amp; demo</a> ·
  <a href="docs/data.md">Dataset</a> ·
  <a href="docs/evaluation.md">Evaluation</a> ·
  <a href="#leaderboard">Leaderboard</a> ·
  <a href="https://github.com/Thronedoct/VideoLive/releases/tag/v0.1.0">SPOT weights</a> ·
  <a href="#citation">Cite</a>
</p>

## Overview

**Can an agent keep its answer up to date as a video unfolds?** In VideoLive, an agent can publish an answer (**ANSWER**), leave it on screen (**WAIT**) or change it (**REPAIR**). We track what viewers see throughout the video.

![An agent watches someone pour water and then stir a drink. It publishes the first activity and updates the displayed answer when it recognizes the second.](assets/answer-lifecycle.png)

*Video frames from Perception Test, © 2022 DeepMind Technologies Limited, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Across 29 baseline configurations, the best system completes **23.50%** of answer lifecycles. SPOT teaches an agent to condition each decision on the answer already on screen. On MMDuet2, it raises lifecycle completion from **3.25% to 8.50%**.

## News

- **December 2026** — 🎉 VideoLive was accepted at ICLR 2027.

## Quick start

Explore four recorded cases in the [interactive demo](https://thronedoct.github.io/VideoLive/). For offline use, download [VideoLive.html](https://github.com/Thronedoct/VideoLive/releases/download/v1.0.0/VideoLive.html) and open it in a browser. You can also [build the demo locally](website/README.md).

### Replay the published result on CPU

From the repository root, use Python 3.10 or later to score all 400 SPOT trajectories from their logged actions and cached judgments. This takes only the Python standard library.

```bash
python -m videolive score --core400 --manifest configs/core400.jsonl \
  --traces results/spot-core400/traces.jsonl \
  --judgments results/spot-core400/judgments.jsonl \
  --probes results/spot-core400/probes.jsonl
```

See the [replay bundle](results/spot-core400/) for all eight metrics or the [single-trajectory example](docs/evaluation.md#try-one-trajectory) for a worked scoring example.

Expected scores include **LCS 8.50**, **VAT 22.60** and **Overall 25.72**. The command reuses the recorded predictions and does not download videos or weights.

## Dataset

Core-400 follows one answer lifecycle in each of 400 videos, with 100 videos each for Retention, Replacement, Withdrawal, and Formation. SPOT trains on 1,100 separate videos. Both sets draw from the official Perception Test `valid` pool and CaptainCook4D, with [no shared source recordings](docs/data.md#how-videolive-separates-training-and-evaluation).

![Core-400 composition by lifecycle and content family, video durations by source, and total observation time per lifecycle.](assets/core400-overview.png)

The ring groups videos by content: **MAN** = object manipulation, **DSP** = display and gestures, **CTL** = access and controls, **CK** = cooking procedures, and **SO** = simulated or other actions. The 360 Perception Test clips have a median duration of 6.25 seconds, while the 40 CaptainCook4D clips have a median duration of 48.29 seconds. Together they span 84.59 minutes. [Explore the per-video data.](results/composition/core400_figure_records.csv)

[Core-400 manifest](configs/core400.jsonl) · [SPOT training manifest](configs/spot-train.jsonl) · [Download the original media and verify hashes](docs/data.md)

## Evaluation

- **Try your own model.** Run the [CPU adapter example](examples/custom_model/) with `python -m examples.custom_model.run --output outputs/demo`. It collects actions and probes, then scores one synthetic episode with cached verdicts.
- **Score new predictions.** Follow the [evaluation guide](docs/evaluation.md#score-a-new-model) to prepare semantic judgments and compute all eight metrics.
- **Compare interfaces.** The [interface guide](docs/interfaces.md) summarizes the 16 incremental configurations. The included model runner supports MMDuet2 with or without SPOT.

## Leaderboard

**[All 29 baselines, SPOT and the human reference (CSV)](results/core400.csv)** · [Per-trajectory records](results/baselines/) · [Transfer results](results/transfer.csv)

Selected results on Core-400 include the human reference, four baselines and the MMDuet2 comparison with SPOT. Overall averages LCS, Valid Answer Time, Understanding and Temporal decision.

| System | LCS | Valid Answer Time | Understanding | Temporal decision | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 19.00 | 43.04 | 40.67 | 42.51 | 36.30 |
| Gemini 3.8 Flash | 23.50 | 45.04 | 39.92 | 37.69 | 36.54 |
| GPT-6 Sol | 20.75 | 42.14 | 40.67 | 34.27 | 34.46 |
| Qwen3.8-Omni-Flash-Realtime | 14.79 | 36.82 | 37.26 | 42.34 | 32.80 |
| Qwen3.8-27B | 17.00 | 29.76 | 31.17 | 37.62 | 28.89 |
| MMDuet2 | 3.25 | 8.95 | 21.33 | 28.23 | 15.44 |
| MMDuet2 + SPOT | 8.50 | 22.60 | 31.00 | 40.77 | 25.72 |

[Coverage](results/baselines/coverage.csv) is 400/400 for 27 baselines. Both Omni-Flash Realtime configurations have 399/400, with the same missing Withdrawal example. All scores use the applicable observations.

## Run SPOT on four videos

Set up the [MMDuet2 environment and base weights](docs/models.md), then [verify and unpack the SPOT archive](docs/models.md#verify-the-spot-download) under `checkpoints/`. Set `DATA_ROOT` to the [source media directory](docs/data.md). The example uses four short Perception Test videos, one per lifecycle type.

```bash
CUDA_VISIBLE_DEVICES=0 python -m videolive.models.run \
  --manifest examples/spot-four.jsonl --weights checkpoints/MMDuet2 \
  --upstream external/MMDuet2/proactive_eval --adapter checkpoints/SPOT \
  --data-root "$DATA_ROOT" --cache outputs/core-frames --output outputs/spot-four
```

The runner writes the agent's time-stamped decisions to `natural.jsonl` and four probe records per video to `probe.jsonl` in the output directory. In the Replacement example (`video_2139`), the recorded run publishes at 1.0 s and updates the answer at 6.5 s and 9.0 s.

To train the adapter, follow the [SPOT training guide](docs/spot.md). You can verify all 2,276 training trajectories and the five-epoch schedule on CPU with `python -m videolive.training.train --verify`.

## Citation

[Download BibTeX](website/data/videolive.bib) · [Citation metadata](CITATION.cff)

<!-- bibtex:start -->

```bibtex
@inproceedings{deng2027videolive,
  title     = {{VideoLive}: Benchmarking Stateful Real-Time Audio-Visual Agents},
  author    = {Jiahang Deng and Peize He and Rui Huang and
               Lingxiao Jing and Tinghao Wang and Yuxuan Shi and
               Zhirong Shen and Yiting Shao and Yaosong Du and
               Lingbei Meng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=bLx8SNwU8u}
}
```

<!-- bibtex:end -->

## License

- **Code.** VideoLive's original software uses [Apache-2.0](LICENSE).
- **SPOT weights.** Built with Qwen. The [MMDuet2 adapter](https://github.com/Thronedoct/VideoLive/releases/tag/v0.1.0) is for **non-commercial research and evaluation** under the [Qwen Research License](https://huggingface.co/wangyueqian/MMDuet2/blob/main/LICENSE). Commercial use requires a separate license from Alibaba Cloud.
- **Data and media.** The source annotations, videos and adapted excerpts retain their [dataset-specific terms and credits](NOTICE.md).

## Code and data inquiries

<!-- contact:start -->
<a href="mailto:oct0pus@sjtu.edu.cn">oct0pus@sjtu.edu.cn</a> · <a href="mailto:dengjh2019@163.com">dengjh2019@163.com</a>
<!-- contact:end -->
