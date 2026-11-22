"""Train SPOT on MMDuet2 using current-turn gradients and a teacher KV history."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from videolive.models.media import frame_paths, read_manifest
from .recipe import DEFAULT_SCHEDULE, read_schedule, reference_at, target_reply, verify_schedule


def trajectory_backward(model, processor, row, job, frames):
    import torch
    from .streaming import StreamState, commit_turn, prepare_turn, turn_batch, turn_loss

    by_time = defaultdict(list)
    for t, public, reply in job["instances"]:
        by_time[t].append((public, reply))
    count = len(job["instances"])
    state = StreamState.empty()
    model.reset_status()
    model.rope_deltas = None
    for t in range(0, row["duration_ms"], 500):
        teacher = target_reply(reference_at(row, t), state.public_answer)
        chunk = [{"media_time_ms": t, "path": frames[t]}]
        teacher_batch = turn_batch(processor, row, chunk, t, state.public_answer, teacher, first=t == 0)
        visual_cache = {}
        canonical = prepare_turn(model, teacher_batch, state, visual_cache=visual_cache, visual_key=t)
        for public, reply in by_time[t]:
            if (public, reply) == (state.public_answer, teacher):
                prepared = canonical
            else:
                batch = turn_batch(processor, row, chunk, t, public, reply, first=t == 0)
                prepared = prepare_turn(model, batch, state, visual_cache=visual_cache, visual_key=t)
            loss = turn_loss(model, prepared, state)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {row['trajectory_id']} / {t} ms")
            (loss / count).backward()
        commit_turn(model, canonical, state, time_ms=t, reply=teacher)


def train(args, rows, schedule):
    import torch
    from peft import get_peft_model, LoraConfig, PeftModel
    from videolive.models.mmduet2 import load_base
    from videolive.models.vision_attention import install_grouped_vision_attention

    jobs = schedule["trajectories"]
    sizes = schedule["update_sizes"]
    end = len(sizes) if args.stop_after is None else args.stop_after
    if not 1 <= end <= len(sizes) or args.save_every < 1:
        raise ValueError("Invalid update range or checkpoint interval")
    if args.output.exists():
        raise FileExistsError(f"Select a new checkpoint directory: {args.output}")
    inputs = dict(manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  schedule=hashlib.sha256(DEFAULT_SCHEDULE.read_bytes()).hexdigest(),
                  weights=str(args.weights.resolve()), upstream=str(args.upstream.resolve()))
    torch.manual_seed(17)
    torch.set_num_threads(4)
    model, processor = load_base(args.weights, args.upstream, args.device)
    start = 0
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume / "state.pt", map_location="cpu", weights_only=True)
        if resume_state.get("inputs") != inputs:
            raise ValueError("Resume checkpoint uses different data or base model")
        start = resume_state["updates"]
        if not 0 < start < end:
            raise ValueError("Resume checkpoint is outside the requested update range")
        trained = PeftModel.from_pretrained(model, args.resume / "adapter", is_trainable=True)
    else:
        trained = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"))
    base = trained.get_base_model()
    install_grouped_vision_attention(base)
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
            trajectory_backward(base, processor, row, job, frames)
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
