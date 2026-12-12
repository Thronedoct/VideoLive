"""Run one semantic query per generation with a local causal language model."""
import hashlib
import json
import os
from pathlib import Path

from .evaluation import read_jsonl
from .identity import snapshot as identify_snapshot
from .semantics import PROTOCOL_ID, parse_verdict, task_id


def _generate(tasks, snapshot):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": 0})
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model.eval()
    with torch.inference_mode():
        for task in tasks:
            prompt = tokenizer.apply_chat_template([dict(role="user", content=task["prompt"])],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            generated = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
            raw = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                   skip_special_tokens=True).strip()
            yield dict(task_id=task["task_id"], correct=parse_verdict(raw))


def _run_identity(snapshot, tasks):
    ids = "\n".join(task["task_id"] for task in tasks)
    return dict(protocol=PROTOCOL_ID, generation="greedy-bf16-no-thinking-8192-v1",
                model=identify_snapshot(snapshot), tasks_sha256=hashlib.sha256(ids.encode()).hexdigest())


def _completed(stream, tasks, *, partial):
    """Validate the committed prefix; a final unterminated partial line can be retried."""
    count = 0
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            return count
        if partial and not line.endswith(b"\n"):
            stream.seek(start)
            stream.truncate()
            return count
        row = json.loads(line)
        if (count >= len(tasks) or not isinstance(row, dict) or set(row) != {"task_id", "correct"}
                or row["task_id"] != tasks[count]["task_id"] or type(row["correct"]) is not bool):
            raise ValueError(f"unexpected verdict at row {count + 1}")
        count += 1


def run_judge(task_path, model_path, output, *, resume=False):
    import fcntl  # The local GPU judge runs on Linux.

    output = Path(output)
    partial = output.with_name(output.name + ".partial")
    record = output.with_name(output.name + ".run.json")
    snapshot = Path(model_path).resolve(strict=True)
    tasks = list(read_jsonl(task_path))
    if not tasks:
        raise ValueError("expected a nonempty prompt file")
    seen = set()
    for task in tasks:
        key = task_id(task["prompt"])
        if task["protocol_id"] != PROTOCOL_ID or task["task_id"] != key or key in seen:
            raise ValueError("invalid or duplicate semantic task")
        seen.add(key)

    identity = _run_identity(snapshot, tasks)
    # All writers for this output lock the same run record.
    with record.open("a+", encoding="utf-8") as metadata:
        try:
            fcntl.flock(metadata, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another judge is writing this output") from exc
        metadata.seek(0)
        saved = metadata.read()
        has_verdict_file = output.exists() or partial.exists()
        if (saved or has_verdict_file) and not resume:
            raise ValueError("choose a new output or continue this run with --resume")
        try:
            previous = json.loads(saved)
        except json.JSONDecodeError:
            # The first run may have stopped while writing its header.
            previous = None
        if (has_verdict_file or previous is not None) and previous != identity:
            raise ValueError("resume requires the original task list and local model snapshot")
        if output.exists():
            with output.open("rb") as stream:
                if partial.exists() or _completed(stream, tasks, partial=False) != len(tasks):
                    raise ValueError("inconsistent completed output")
            return
        if not partial.exists():
            metadata.seek(0)
            metadata.truncate()
            json.dump(identity, metadata, sort_keys=True)
            metadata.flush()
            os.fsync(metadata.fileno())
        with partial.open("r+b" if partial.exists() else "x+b") as stream:
            count = _completed(stream, tasks, partial=True)
            if count < len(tasks):
                for verdict in _generate(tasks[count:], snapshot):
                    stream.write((json.dumps(verdict) + "\n").encode())
                    stream.flush()
                    count += 1
            if count != len(tasks):
                raise ValueError("incomplete judge output")
            os.fsync(stream.fileno())
        partial.replace(output)
