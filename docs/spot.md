# Train SPOT

SPOT teaches a streaming model which reply to produce given the answer already on display. At each supervision point, two examples share the same video evidence and teacher history. One uses the teacher's displayed answer and the other uses an alternative display. A supported activity that differs from the display calls for publishing that activity. A correct display or an interval with no supported answer calls for `NO REPLY`. The explicit answer `No annotated action` is a publishable state.

## Inspect the training pairs

Run this CPU check from the repository root.

```bash
python -m videolive.training.train --verify
```

It reconstructs every pair from the trajectory, scoped activity vocabulary and decision schedule, then checks the targets against the annotated activity at each decision time. The included schedule covers 2,276 trajectories from 1,100 source videos. Each epoch has 10,524 paired decision points and 21,048 supervision instances, including 12,319 silence targets and 8,729 publication targets. The five-epoch run covers 11,380 trajectory visits and 4,190 optimizer updates.

The training trajectories and source intervals are in [the training manifest](../configs/spot-train.jsonl). The compressed schedule in `videolive/training/spot_schedule.json.gz` preserves trajectory order, the two displays and their targets at each decision time, and the number of trajectories grouped into each optimizer update. To inspect a pair:

```python
from videolive.training.recipe import read_schedule
job = read_schedule()["trajectories"][0]
print(job["trajectory_id"])
print(job["instances"][:2])  # Each record is [episode time in ms, display, target].
```

## Fit the adapter

Install the [model environment](models.md) and obtain the [source videos](data.md). Point `DATA_ROOT` to the media directory. The native model and processor are loaded locally.

```bash
CUDA_VISIBLE_DEVICES=0 python -m videolive.training.train \
  --manifest configs/spot-train.jsonl --weights checkpoints/MMDuet2 \
  --upstream external/MMDuet2/proactive_eval --data-root "$DATA_ROOT" \
  --cache outputs/train-frames --output outputs/spot
```

Training uses LoRA on the decoder's query, key, value and output projections (rank 16, alpha 32). The processor sees a 500 ms turn with its current frame, question and display. Gradients apply to the current assistant reply. The two branches reuse the detached teacher history, and only the canonical teacher turn advances it. The trainer averages supervised losses within each trajectory, accumulates the scheduled group of trajectories on one GPU, clips the gradient norm to 1, and applies AdamW with a learning rate of 0.00002.

To run one optimizer update first, add `--stop-after 1` and choose a separate output directory. The trainer saves an adapter and optimizer state every 128 updates and at the requested stopping point. Resume from one of its complete checkpoint directories with `--resume outputs/spot/update-0128`, using the same model, manifest and frames, and a new destination such as `--output outputs/spot-continued`.

Each pair shares the decoded frame, image processor output, position grid and frozen vision features. Each branch still verifies its own prompt boundary and target. Add `--feature-cache /tmp/spot-vision` to reuse frozen visual features across epochs. Use a fast local volume with room for one feature tensor per distinct frame. The default keeps features only during the current turn. The disk cache is keyed by the run inputs, runtime, pixel tensor and grid.

Training checkpoints bind the optimizer to the adapter file digests and the same model and media identity as inference. Start a fresh run for legacy path-only checkpoints. Released adapters can still be loaded directly for inference.

The final adapter is under `update-4190/adapter`. Pass it to the [MMDuet2 runner](models.md). The paper reports **8.50 Lifecycle Completion Score** and **25.72 Overall** on Core-400. The [released event traces and semantic judgments](../results/spot-core400/) support direct replay of those measurements. The companion weight package, `VideoLive-SPOT-adapter.zip`, contains the trained LoRA adapter. The [four-video example](../README.md#run-spot-on-four-videos) uses it with the MMDuet2 base weights.
