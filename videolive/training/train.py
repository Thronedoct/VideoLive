"""Train SPOT on MMDuet2 using current-turn gradients and a teacher KV history."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from videolive.identity import digest_record, sha256_file, snapshot
from videolive.models.media import INTERVAL_MS, frame_paths, read_manifest, run_inputs
from .recipe import DEFAULT_SCHEDULE, read_schedule, reference_at, target_reply, verify_schedule


def trajectory_backward(model, processor, row, job, frames, feature_cache=None):
    import torch
    from .streaming import StreamState, TurnImage, commit_turn, prepare_turn, turn_batch, turn_loss

    by_time = defaultdict(list)
    for t, public, reply in job["instances"]:
        by_time[t].append((public, reply))
    count = len(job["instances"])
    state = StreamState.empty()
    model.reset_status()
    model.rope_deltas = None
    for t in range(0, row["duration_ms"], INTERVAL_MS):
        teacher = target_reply(reference_at(row, t), state.public_answer)
        image = TurnImage(processor, frames[t])

        def prepare(public, reply):
            batch = turn_batch(image, row, t, public, reply)
            return prepare_turn(model, batch, state, image, feature_cache)

        canonical = prepare(state.public_answer, teacher)
        for public, reply in by_time[t]:
            if (public, reply) == (state.public_answer, teacher):
                prepared = canonical
            else:
                prepared = prepare(public, reply)
            loss = turn_loss(model, prepared, state)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {row['trajectory_id']} / {t} ms")
            (loss / count).backward()
        commit_turn(model, canonical, state, time_ms=t, reply=teacher)


def train(args, rows, schedule):
    import torch
    from peft import get_peft_model, LoraConfig, PeftModel
    from videolive.models.mmduet2 import configure_attention, load_base

    jobs = schedule["trajectories"]
    sizes = schedule["update_sizes"]
    end = len(sizes) if args.stop_after is None else args.stop_after
    if not 1 <= end <= len(sizes) or args.save_every < 1:
        raise ValueError("Invalid update range or checkpoint interval")
    if args.output.exists():
        raise FileExistsError(f"Select a new checkpoint directory: {args.output}")
    inputs = run_inputs(args, training=True)
    inputs["schedule"] = sha256_file(DEFAULT_SCHEDULE)
    torch.manual_seed(17)
    torch.set_num_threads(4)
    model, processor = load_base(args.weights, args.upstream, args.device)
    start = 0
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume / "state.pt", map_location="cpu", weights_only=True)
        if resume_state.get("inputs") != inputs:
            raise ValueError("Resume checkpoint uses different data or base model")
        if resume_state.get("adapter") != snapshot(args.resume / "adapter")["sha256"]:
            raise ValueError("Resume adapter differs from the one saved with this optimizer")
        start = resume_state["updates"]
        if not 0 < start < end:
            raise ValueError("Resume checkpoint is outside the requested update range")
        trained = PeftModel.from_pretrained(model, args.resume / "adapter", is_trainable=True)
    else:
        trained = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"))
    base = trained.get_base_model()
    configure_attention(base, training=True)
    feature_cache = None
    if args.feature_cache:
        if any(p.requires_grad for p in base.visual.parameters()):
            raise ValueError("Feature caching requires a frozen vision tower")
        feature_cache = args.feature_cache / digest_record(dict(
            inputs=inputs, dtype=str(base.visual.dtype), device=torch.cuda.get_device_name(args.device)))
    trained.train()
    trained.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [p for p in trained.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        torch.set_rng_state(resume_state["cpu_rng"])
        torch.cuda.set_rng_state(resume_state["cuda_rng"], device=args.device)
        del resume_state
    args.output.mkdir(parents=True, exist_ok=False)
    visits = sum(sizes[:start])
    for update in range(start, end):
        size = sizes[update]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(size):
            job = jobs[(visits + offset) % len(jobs)]
            row = rows[job["trajectory_id"]]
            frames = frame_paths(row, args.cache, args.data_root)
            trajectory_backward(base, processor, row, job, frames, feature_cache)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(size)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        visits += size
        print(json.dumps(dict(update=update + 1, trajectory_visits=visits, gradient_norm=float(norm))), flush=True)
        if (update + 1) % args.save_every == 0 or update + 1 == end:
            with TemporaryDirectory(dir=args.output) as tmp:
                folder = Path(tmp) / "checkpoint"
                trained.save_pretrained(folder / "adapter")
                torch.save(dict(updates=update + 1, inputs=inputs, optimizer=optimizer.state_dict(),
                                adapter=snapshot(folder / "adapter")["sha256"],
                                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(args.device)),
                           folder / "state.pt")
                folder.rename(args.output / f"update-{update+1:04d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/spot-train.jsonl"))
    parser.add_argument("--verify", action="store_true", help="Validate all SPOT pairs on CPU")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--feature-cache", type=Path, help="Optional local frozen vision feature directory")
    parser.add_argument("--output", type=Path, help="New directory for this run or continuation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-every", type=int, default=128, metavar="UPDATES")
    parser.add_argument("--stop-after", type=int, metavar="UPDATE")
    parser.add_argument("--resume", type=Path, help="Checkpoint directory from this trainer")
    args = parser.parse_args(argv)
    rows = {row["trajectory_id"]: row for row in read_manifest(args.manifest)}
    schedule = read_schedule(DEFAULT_SCHEDULE)
    print(json.dumps(verify_schedule(rows, schedule)), flush=True)
    if not args.verify:
        if not all((args.weights, args.upstream, args.cache, args.output)):
            parser.error("Training requires --weights, --upstream, --cache and --output")
        train(args, rows, schedule)


if __name__ == "__main__":
    main()
