# Data

## How VideoLive separates training and evaluation

VideoLive assigns **whole source recordings** to SPOT training or Core-400 evaluation. A training video can supply several trajectories. Core-400 uses one trajectory per video, with 100 each for Retention, Replacement, Withdrawal and Formation.

| Source | SPOT videos | SPOT trajectories | Core-400 videos | Core-400 trajectories |
| --- | ---: | ---: | ---: | ---: |
| Perception Test (official `valid` split) | 1,000 | 1,913 | 360 | 360 |
| CaptainCook4D | 100 | 363 | 40 | 40 |
| Total | 1,100 | 2,276 | 400 | 400 |

Both [SPOT](../configs/spot-train.jsonl) and [Core-400](../configs/core400.jsonl) use Perception Test's official `valid` pool. The two VideoLive sets share **zero source IDs, video hashes or separate audio hashes**. These checks cover the released manifests. They do not measure overlap with a base model's pretraining data.

Run `python -m unittest discover -s tests -p test_release_data.py` from the repository root to check the split without downloading media.

## Prepare source media

Download the source media from the [Perception Test repository](https://github.com/google-deepmind/perception_test) and [CaptainCook4D project](https://captaincook4d.github.io/captain-cook/) under each dataset's terms. Perception Test pairs each MP4 with a WAV of the same stem. CaptainCook4D stores audio in the video and has a null `audio_path`. The manifests specify the exact filenames relative to your media directory.

```text
PerceptionTest/raw/valid/videos/video_10751.mp4
PerceptionTest/raw/valid/audios/video_10751.wav
CaptainCook4D/raw/captain_cook_4d/gopro/resolution_360p/16_20_360p.mp4
```

Run from the repository root. Set `DATA_ROOT` to your media directory. Omit the output argument to check a local installation, or supply a new output filename to produce a manifest for a tool that expects absolute media paths.

```bash
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/core400.jsonl
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/spot-train.jsonl
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/spot-train.jsonl --verify-hashes
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/core400.jsonl --verify-hashes --output outputs/core400-local.jsonl
```

`source_media_start_ms` is the offset of the episode in the source file. Evidence and decision times are on the episode clock. To seek to an episode time in the video, add the episode time to the source offset. The manifest retains both clocks, the scoped question, the reference activities, transition labels, media hashes, and modality fields. The four transition codes are `stable`, `a_to_b`, `a_to_none`, and `none_to_a`, respectively.

The Core-400 digests match the evaluation input records. The training manifest includes digests computed from the source media used for the release. A media file can be shared by several training trajectories, so the verifier reads each distinct file once.
