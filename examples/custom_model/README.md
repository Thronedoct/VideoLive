# Connect a video model

From the repository root, try a synthetic episode with Python 3.10 or later. This example needs no GPU, video download or model weights.

```bash
python -m examples.custom_model.run --output outputs/demo
```

The toy sensor reports pouring at 0.50 s and stirring at 2.50 s. The agent waits while the display is correct and repairs it at 2.50 s. LCS and VAT both reach 100 on this one illustrative episode. The [worked scoring example](../../docs/evaluation.md#try-one-trajectory) delays the repair to 3.00 s, reducing VAT to 83.33.

Look in `outputs/demo/` for `natural.jsonl` (public decisions), `probe.jsonl` (four phase queries) and `tasks.jsonl` (deduplicated judge prompts). The demo uses [cached verdicts](../replay/verdicts.jsonl) for the toy utterances only. Choose a fresh directory on each run.

## Replace the toy sensor

1. Load weights once in `Adapter.__init__` in [adapter.py](adapter.py). Clear the model's conversation and attention cache in `reset`. Keep the weights loaded.
2. Replace `predict` with your own inference. In video mode, `self.frames` contains the ordered JPEG paths observed so far. `self.question` holds the scoped question. `time_ms` is the current time in the episode and `public` is the text currently on screen, or `None`. For an incremental model, ingest only the new paths passed to `turn`. Never read later frames or reference labels.
3. On an independent content query, return a short answer. Otherwise return `NO REPLY` to keep the current display, or answer text to publish it. The shared action parser converts publications into ANSWER or REPAIR. An explicit answer such as “No annotated action” is a publication.
4. Install your model dependencies and OpenCV, then [prepare the media](../../docs/data.md). Test the four-example manifest first.

```bash
python -m examples.custom_model.run --manifest examples/spot-four.jsonl \
  --data-root "$DATA_ROOT" --cache outputs/core-frames --output outputs/custom
```

For all 400 videos change the manifest to `configs/core400.jsonl` and choose another output directory. The video run exports judge prompts and never uses toy verdicts. Follow the [judge and replay instructions](../../docs/evaluation.md#score-a-new-model) with this output directory. For the four-video example use the same subset manifest and omit `--core400`.

The [shared collector](../../videolive/models/run.py) handles 2 FPS scheduling, the last partial interval, display state and probe timing. Each content query starts fresh. Action probes use their own carried display. The template covers a video-only interface. See [the interface guide](../../docs/interfaces.md) for the differences between the systems in the paper.
