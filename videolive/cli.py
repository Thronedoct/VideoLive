"""Command-line entry points for semantic judgment and benchmark replay."""
import argparse
import json
import sys
from pathlib import Path

from .evaluation import evaluate, read_jsonl
from .judging import bind_tasks


def save_json(value, path=None):
    result = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(result)
    else:
        Path(path).write_text(result, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="videolive")
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score cached natural judgments and four scored phase probes")
    tasks = commands.add_parser("judge-tasks", help="export unique semantic prompts from raw model outputs")
    replay = commands.add_parser("replay", help="score raw outputs from cached prompt verdicts")
    judge = commands.add_parser("judge", help="run a local semantic judge on exported prompts")
    judge.add_argument("--tasks", required=True, help="input prompt file (JSONL)")
    judge.add_argument("--model", required=True, help="local Hugging Face causal LM snapshot")
    judge.add_argument("--output", required=True, help="new verdict file (JSONL)")
    judge.add_argument("--resume", action="store_true", help="continue a run with the same tasks and local model")
    for command in (score, tasks, replay):
        command.add_argument("--manifest", required=True, help="trajectory manifest (JSONL)")
        command.add_argument("--traces", required=True, help="natural event stream (JSONL)")
        command.add_argument("--probes", required=True, help="four probe rows per trajectory (JSONL)")
    for command in (score, replay):
        command.add_argument("--core400", action="store_true", help="require four groups of 100 distinct videos")
        command.add_argument("--output", help="write full JSON report including per-trajectory scores")
    score.add_argument("--judgments", required=True, help="cached event/reference judgments (JSONL)")
    tasks.add_argument("--output", required=True, help="output prompt file (JSONL)")
    replay.add_argument("--verdicts", required=True, help="prompt verdict rows with task_id and correct (JSONL)")
    args = parser.parse_args(argv)
    try:
        if args.command == "judge":
            from .local_judge import run_judge
            run_judge(args.tasks, args.model, args.output, resume=args.resume)
            return
        gold, events, probes = (list(read_jsonl(path)) for path in (args.manifest, args.traces, args.probes))
        if args.command == "score":
            judgments = read_jsonl(args.judgments)
        elif args.command == "judge-tasks":
            prompts, _, _ = bind_tasks(gold, events, probes)
            with Path(args.output).open("w", encoding="utf-8") as stream:
                for prompt in prompts:
                    stream.write(json.dumps(prompt, ensure_ascii=False) + "\n")
            return
        else:
            cache = {}
            for row in read_jsonl(args.verdicts):
                if row["task_id"] in cache or type(row["correct"]) is not bool:
                    raise ValueError("duplicate task or invalid cached verdict")
                cache[row["task_id"]] = row["correct"]
            _, judgments, probes = bind_tasks(gold, events, probes, cache)
        result = evaluate(gold, events, judgments, probes, core400=args.core400)
        if args.output:
            save_json(result, args.output)
        else:
            result.pop("per_trajectory")
            save_json(result)
    except (KeyError, ValueError, OSError, TypeError, ImportError) as exc:
        parser.exit(2, f"videolive: {exc}\n")
