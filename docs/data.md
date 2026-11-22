# Data

Core-400 contains 400 source videos and one trajectory per video. Retention, Replacement, Withdrawal and Formation each contribute 100 trajectories. The corpus draws 360 videos from Perception Test and 40 from CaptainCook4D. The SPOT training manifest contains 2,276 trajectories from 1,100 other source videos.

Download the source media from the [Perception Test repository](https://github.com/google-deepmind/perception_test) and [CaptainCook4D project](https://captaincook4d.github.io/captain-cook/) under each dataset's terms. The manifests specify the exact filenames. Under your media directory the layout is:

```text
PerceptionTest/raw/valid/videos/video_10751.mp4
PerceptionTest/raw/valid/audios/video_10751.wav
CaptainCook4D/raw/captain_cook_4d/gopro/resolution_360p/16_20_360p.mp4
```

Run from the repository root. Set `DATA_ROOT` to your media directory. Omit the output argument to check a local installation, or supply a new output filename to produce a manifest for a tool that expects absolute media paths.

```bash
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/core400.jsonl
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/spot-train.jsonl
python scripts/prepare_data.py --data-root "$DATA_ROOT" --manifest configs/core400.jsonl --verify-hashes --output outputs/core400-local.jsonl
```

`source_media_start_ms` is the offset of the episode in the source file. Evidence and decision times are on the episode clock. To seek to an episode time in the video, add the episode time to the source offset. The manifest retains both clocks, the scoped question, the reference activities, transition labels, media hashes, and modality fields. The four transition codes are `stable`, `a_to_b`, `a_to_none`, and `none_to_a`, respectively.

The Core-400 digests match the evaluation input records. The training manifest includes digests computed from the source media used for the release. A media file can be shared by several training trajectories, so the verifier reads each distinct file once.
