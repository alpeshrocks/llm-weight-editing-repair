"""Command line: freeze the sets and the corruption suite, run episodes, report, demo."""

import argparse
import json
import logging
from pathlib import Path

from weightedit.corrupt import build_suite, read_suite, write_suite
from weightedit.experiment import Paths, load_context, plan, run_chunk
from weightedit.tasks import encode_set, read_set, write_sets
from weightedit.tokenizer import BPETokenizer


def _seeds(text: str) -> list[int]:
    if "-" in text:
        low, high = text.split("-")
        return list(range(int(low), int(high) + 1))
    return [int(part) for part in text.split(",")]


def cmd_freeze_sets(args: argparse.Namespace) -> int:
    print(json.dumps(write_sets(Path(args.root) / "data"), indent=2))
    return 0


def cmd_freeze_suite(args: argparse.Namespace) -> int:
    import torch

    from weightedit.gpt import load_model

    torch.set_num_threads(4)
    paths = Paths(Path(args.root))
    tokenizer = BPETokenizer.load(paths.tokenizer)
    practice = encode_set(tokenizer, read_set(paths.data / "practice.jsonl"))
    suite, calibration = build_suite(load_model(paths.target), practice)
    write_suite(paths.data / "corruption_suite.json", suite)
    out = paths.results / "calibration.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in calibration))
    for case in suite:
        print(case.case_id, case.kind, case.matrix, case.other or "")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    paths = Paths(Path(args.root))
    ctx = load_context(paths, need_improve="improve" in args.tasks)
    if args.suite:
        ctx.suite = read_suite(Path(args.suite))
    items = plan(ctx, args.tasks.split(","), args.editors.split(","), _seeds(args.seeds))
    rows = Path(args.rows) if args.rows else paths.results / "raw" / "episodes.jsonl"
    ran = run_chunk(ctx, items, rows, rows.parent / "traces", args.max_minutes * 60)
    print(f"ran {ran} episodes; rows in {rows}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from weightedit.report import write_report

    write_report(Path(args.root))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from weightedit.demo import run_demo

    run_demo(Path(args.root))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="weightedit", description=__doc__)
    parser.add_argument("--root", default=".", help="repository root")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze-sets").set_defaults(func=cmd_freeze_sets)
    sub.add_parser("freeze-suite").set_defaults(func=cmd_freeze_suite)
    run = sub.add_parser("run")
    run.add_argument("--tasks", default="repair")
    run.add_argument("--editors", required=True)
    run.add_argument("--seeds", default="0")
    run.add_argument("--max-minutes", type=float, default=7.0)
    run.add_argument("--rows", default="")
    run.add_argument("--suite", default="", help="cases to run instead of the frozen suite")
    run.set_defaults(func=cmd_run)
    sub.add_parser("report").set_defaults(func=cmd_report)
    sub.add_parser("demo").set_defaults(func=cmd_demo)
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
