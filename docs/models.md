# Run MMDuet2

The native adapter streams video at 2 FPS and uses the upstream proactive inference client to retain conversation history and visual state. At each decision, a text reply publishes or updates the displayed answer. The native silence token `NO REPLY` leaves the display unchanged. At the first natural decision (500 ms, or the end of a shorter clip), the model receives the question and all frames observed so far. Subsequent decisions receive new frames and the current displayed answer.

## Install the optional model environment

Use Linux, Python 3.10, a CUDA-capable GPU with bfloat16 support, and a separate environment for the model. The evaluation replay runs independently of these dependencies.

```bash
python3.10 -m venv .venv-model
source .venv-model/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'numpy<2' transformers==4.49.0 accelerate==1.3.0 peft==0.14.0 \
  'qwen-vl-utils[decord]==0.0.8' opencv-python-headless==4.11.0.86 pillow six
python -m pip install -e .
git clone https://github.com/yellow-binary-tree/MMDuet2.git external/MMDuet2
git -C external/MMDuet2 checkout 7bd91d5239adcb273df0977bc6c23faff950912c
huggingface-cli download wangyueqian/MMDuet2 --local-dir checkpoints/MMDuet2
```

Set `DATA_ROOT` as described in the [data guide](data.md). `--weights` points to the checkpoint directory containing model shards and tokenizer files. `--upstream` points to the matching checkout's `proactive_eval` directory. The native implementation uses PyTorch SDPA. Each GPU process should see its own device as `cuda:0`.

## Verify the SPOT download

For SPOT, download [VideoLive-SPOT-adapter.zip from v0.1.0](https://github.com/Thronedoct/VideoLive/releases/tag/v0.1.0) into the repository root. On Linux, verify the archive before unpacking it into a fresh destination.

~~~bash
echo 'fdad599f36972c3c9cc32d8fe2006181b6c7939413d8b6fcd488e987a3fbf0f6  VideoLive-SPOT-adapter.zip' | sha256sum -c - &&
  unzip -n VideoLive-SPOT-adapter.zip -d checkpoints
~~~

**Built with Qwen.** The weights are for non-commercial research and evaluation under the [Qwen Research License](https://huggingface.co/wangyueqian/MMDuet2/blob/main/LICENSE). The archive includes the license and notice. Its adapter weights are unchanged for the ICLR code release.

## Collect a run

From the repository root, create a one-trajectory input to exercise the full inference and scoring path. Use a new output directory for each run.

```bash
mkdir -p outputs
head -n 1 configs/core400.jsonl > outputs/one.jsonl
CUDA_VISIBLE_DEVICES=0 python -m videolive.models.run \
  --manifest outputs/one.jsonl --weights checkpoints/MMDuet2 \
  --upstream external/MMDuet2/proactive_eval --data-root "$DATA_ROOT" \
  --cache outputs/core-frames --output outputs/mmduet2-one
```

For all 400 trajectories, pass `--manifest configs/core400.jsonl`. For the supplied SPOT weights, unpack `VideoLive-SPOT-adapter.zip` under `checkpoints/` and add `--adapter checkpoints/SPOT`. For a locally trained adapter, pass `--adapter outputs/spot/update-4190/adapter`. Completed episodes are saved individually. To continue an interrupted run, repeat its command with `--resume` using the same model and media. Both base and adapted runs share the same verified frame cache. A cache entry binds the manifest video SHA-256, path, source offset, clip duration, sampling interval and OpenCV version. The first decode checks the source bytes. Supply `--data-root` once to populate the `v2/` cache. Legacy JPEG directories remain untouched.

Each launch fingerprints the base, upstream Python files, processor, optional adapter and manifest. On Linux, set `VIDEOLIVE_HASH_CACHE` to a trusted private directory on local storage to reuse SHA-256 digests for shards of at least 256 MiB. Cached digests depend on the resolved path, device, inode, size, modification time and change time. Leave it unset to rehash every launch. The first launch after an upgrade should use a new output directory. Older path-only runs lack the identity needed for a safe resume. A new run writes a per-episode receipt and checks both output files on resume. An incomplete episode is preserved under a separate name when its replacement is ready.

### Which state is shared?

| Path | First turn | Question | History |
| --- | --- | --- | --- |
| Natural stream | 500 ms or earlier clip end, including frame zero | First turn | One native session |
| Content probe | Annotated phase | Every query | Fresh prefix each time |
| Action probe | First identifiable phase | Every query | Separate carried display and session |
| Training | 0 ms | Every turn | Only the teacher advances the detached prefix |

Decoding uses a per-episode RGB cache bounded at 128 MiB. Both modes use grouped vision attention. Only inference enables tiled long-prefix attention and final-logit projection. The model environment can run `python -m unittest discover -s tests` to check attention values, gradients, media reuse and resume behavior.

The output contains two JSONL files.

| File | Contents |
| --- | --- |
| `natural.jsonl` | Decisions in an uninterrupted session, plus the episode end. A final tick at a non-grid clip end can use the accumulated history. |
| `probe.jsonl` | Four annotated phases per trajectory. Each applicable content query starts a fresh session with the prefix through the query time. A separate action session proceeds through the four phases in sequence. |

To score these outputs, follow the [evaluation guide](evaluation.md), supplying the same manifest used for collection. For example, export independent judge questions with

```bash
python -m videolive judge-tasks --manifest outputs/one.jsonl \
  --traces outputs/mmduet2-one/natural.jsonl --probes outputs/mmduet2-one/probe.jsonl \
  --output outputs/mmduet2-one/tasks.jsonl
```

The public implementation covers the native MMDuet2 interface and its trained adapter. The [interface inventory](interfaces.md) describes the other systems evaluated in the paper.
