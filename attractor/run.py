"""Send the experiment prompts to an agent and save one record per request.

    python3 -m attractor.run --agent claude --model sonnet55 --effort medium --dry-run
    python3 -m attractor.run --agent claude --model sonnet55 --effort medium --repeats 5
    python3 -m attractor.run --agent codex --model gpt-6.2-sol --effort medium --dry-run
    python3 -m attractor.run --agent agy --model neon --effort medium --dry-run
    python3 -m attractor.run --agent deepseek --model deepseek-flash --effort low

Before every request the adapter does a dry run (see adapter.py): it runs the harness against a local stand-in
for the model's API and checks what would be sent. A prompt whose dry run fails is not sent; the failure is
recorded. With --dry-run nothing is sent at all: each inspection goes to runs/dry-run/<model>-<effort>/<arm>.json.

Each record goes to runs/<model>-<effort>/run<N>/<arm>.json. Without --run, the runner finishes the first run
that is missing an arm, or else starts the next one. Use --repeats K to execute K sequential runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from .adapter import Adapter, Inspection, Reply
from . import agy_agent, claude_agent, codex_agent, deepseek_agent
from .agy_agent import AgyAdapter
from .claude_agent import ClaudeAdapter
from .codex_agent import CodexAdapter
from .deepseek_agent import DeepSeekAdapter
from .readable import to_text
from .reply import check
from .scores import SCORING_VERSION, score
from .study import ARMS, ROOT, load_prompt, resolve_arms

STUDY_VERSION = "1"
RUNS = ROOT / "runs"
ADAPTERS = {"agy": AgyAdapter, "claude": ClaudeAdapter, "codex": CodexAdapter, "deepseek": DeepSeekAdapter}
CHOICES = {
    "agy": (sorted(agy_agent.MODEL_IDS), agy_agent.EFFORTS, agy_agent.DEFAULT_MODEL, agy_agent.DEFAULT_EFFORT),
    "claude": (sorted(claude_agent.MODEL_IDS), claude_agent.EFFORTS, "sonnet55", "medium"),
    "codex": (("GPT ID from codex debug models --bundled",), codex_agent.EFFORTS, codex_agent.DEFAULT_MODEL,
              codex_agent.DEFAULT_EFFORT),
    "deepseek": (deepseek_agent.MODELS, deepseek_agent.EFFORTS, deepseek_agent.DEFAULT_MODEL,
                 deepseek_agent.DEFAULT_EFFORT),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def config_name(adapter: Adapter, reverse_files: bool = False) -> str:
    suffix = "-rev" if reverse_files else ""
    return "%s-%s%s" % (adapter.model, adapter.effort, suffix)


def record_path(runs: Path, adapter: Adapter, arm: str, number: int, reverse_files: bool = False) -> Path:
    return runs / config_name(adapter, reverse_files) / ("run%d" % number) / (arm + ".json")


def next_run(runs: Path, adapter: Adapter, arms: Sequence[str], reverse_files: bool = False) -> int:
    number = 1
    while all(record_path(runs, adapter, arm, number, reverse_files).exists() for arm in arms):
        number += 1
    return number


def dry_run_path(runs: Path, adapter: Adapter, arm: str, reverse_files: bool = False) -> Path:
    return runs / "dry-run" / config_name(adapter, reverse_files) / (arm + ".json")


def config(adapter: Adapter, harness_version: str, reply: Optional[Reply]) -> dict:
    return {
        "adapter": adapter.name, "adapter_version": adapter.adapter_version,
        "harness_version": harness_version, "model": adapter.model, "model_id": adapter.model_id,
        "effort": adapter.effort, "models_reported": reply.models if reply else None,
        **adapter.settings(),
    }


def make_record(arm: str, adapter: Adapter, number: int = 1, reverse_files: bool = False) -> dict:
    prompt = load_prompt(arm, reverse_files=reverse_files)
    harness_version = adapter.version()
    inspection: Inspection = adapter.inspect(prompt.text)
    start, clock = utc_now(), time.monotonic()
    reply: Optional[Reply] = None
    status, error = "ok", None
    if not inspection.ok:
        status, error = "not_sent", "the dry run failed: " + "; ".join(inspection.failures())
    else:
        try:
            reply = adapter.ask(prompt.text)
            status = reply.status
        except subprocess.TimeoutExpired:
            status, error = "timeout", "no reply in time"
        except RuntimeError as e:
            status, error = "error", str(e)
    elapsed = time.monotonic() - clock
    text = reply.text if reply else None
    checked = check(prompt, text) if status == "ok" and text is not None else None
    scored = score(checked) if checked and checked.valid else None
    usage = asdict(reply.usage) if reply else None
    return {
        "study_version": STUDY_VERSION,
        "run_id": "%s-run%d-%s" % (config_name(adapter, reverse_files), number, arm),
        "run": number,
        "arm": arm,
        "reverse_files": reverse_files,
        "prompt_file": "prompts/%s.txt" % arm,
        "prompt": prompt.text,
        "config": config(adapter, harness_version, reply),
        "inspection": inspection.as_dict(),
        "outcome": {
            "status": status,
            "error": error,
            "reply": text,
            "reasoning": reply.reasoning if reply else None,
            "valid": checked.valid if checked else False,
            "fenced": checked.fenced if checked else None,
            "errors": checked.errors if checked else [status],
            "attracted": scored["attracted"] if scored else None,
            "destination": scored["destination"] if scored else None,
            "scoring_version": SCORING_VERSION,
        },
        "time": dict(usage["time"] if usage else {"elapsed_s": round(elapsed, 3), "harness_duration_ms": None},
                     start_utc=start, end_utc=utc_now()),
        "tokens": usage["tokens"] if usage else None,
        "cost": usage["cost"] if usage else None,
        "harness_output": reply.raw if reply else None,
    }


def describe(inspection: Inspection) -> str:
    if inspection.ok:
        return "dry run passed (%d checks), %d texts added by the harness" % (
            len(inspection.checks), len(inspection.added))
    return "dry run FAILED: " + "; ".join(inspection.failures())


def run_once(adapter: Adapter, arms: Sequence[str], runs: Path, dry_run: bool = False,
             log: Callable[[str], None] = print, number: Optional[int] = None,
             reverse_files: bool = False) -> None:
    if not dry_run:
        number = number or next_run(runs, adapter, arms, reverse_files)
        log_file = runs / config_name(adapter, reverse_files) / ("run%d.log" % number)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        to_screen = log

        def log(line: str) -> None:
            to_screen(line)
            with log_file.open("a", encoding="utf-8") as f:
                f.write("%s  %s\n" % (utc_now(), line))
        log("run %d of %s" % (number, config_name(adapter, reverse_files)))

    for arm in arms:
        prompt = load_prompt(arm, reverse_files=reverse_files)
        if dry_run:
            harness_version = adapter.version()
            inspection = adapter.inspect(prompt.text)
            path = dry_run_path(runs, adapter, arm, reverse_files)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "arm": arm, "reverse_files": reverse_files, "prompt": prompt.text, "inspected_utc": utc_now(),
                "config": config(adapter, harness_version, None),
                "inspection": inspection.as_dict(),
            }, indent=2) + "\n", encoding="utf-8")
            log("%s: %s -> %s" % (arm, describe(inspection), path.relative_to(runs.parent)))
            continue

        assert number is not None
        path = record_path(runs, adapter, arm, number, reverse_files)
        if path.exists():
            log("%s: already recorded, skipped" % path.relative_to(runs.parent))
            continue
        log("%s: inspecting, then sending prompts/%s.txt%s to %s at %s effort ..."
            % (arm, arm, " (reversed)" if reverse_files else "", adapter.model_id, adapter.effort))
        record = make_record(arm, adapter, number, reverse_files=reverse_files)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        path.with_suffix(".txt").write_text(to_text(record), encoding="utf-8")
        o = record["outcome"]
        result_str = (
            "valid, attracted=%s (%s)" % (o["attracted"], o["destination"])
            if o["valid"] else "invalid: " + "; ".join(o["errors"])[:200]
        )
        log("%s: %s; %s, %s in %.1f s" % (
            arm, "dry run passed" if record["inspection"]["ok"] else "dry run failed",
            o["status"], result_str, record["time"]["elapsed_s"]))


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agent", choices=sorted(ADAPTERS), default="claude")
    for index, option in enumerate(("--model", "--effort")):
        help_text = "; ".join("%s: %s (default %s)" % (name, ", ".join(values[index]), values[index + 2])
                              for name, values in CHOICES.items())
        parser.add_argument(option, help=help_text)
    parser.add_argument("--arms", default="all",
                        help="arms to run: all, doc, sig, empty, trim, median, or comma-separated arm names")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--dry-run", action="store_true", help="inspect what would be sent; call no model")
    parser.add_argument("--run", type=int, help="specific run number (default: finish last incomplete or start next)")
    parser.add_argument("--repeats", type=int, default=1, help="how many sequential runs to execute (default: 1)")
    parser.add_argument("--reverse-files", action="store_true",
                        help="show b.py before a.py in the prompt")
    parser.add_argument("--allow-tool", action="append", default=[],
                        help="opt-in tool name tolerated by the agy adapter as a documented harness quirk (repeatable)")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.run is not None and args.repeats != 1:
        parser.error("cannot combine --run with --repeats > 1")
    try:
        arms = resolve_arms(args.arms)
    except ValueError as e:
        parser.error(str(e))
    if args.allow_tool and args.agent != "agy":
        parser.error("--allow-tool is only supported for --agent agy")
    _, _, model, effort = CHOICES[args.agent]
    try:
        if args.agent == "agy":
            adapter = AgyAdapter(args.model or model, args.effort or effort, allow_tools=args.allow_tool)
        else:
            adapter = ADAPTERS[args.agent](args.model or model, args.effort or effort)
    except ValueError as e:
        parser.error(str(e))
    if not adapter.version():
        parser.error("the %s harness did not report a version; is it installed?" % args.agent)

    screen = lambda line: print(line, flush=True)
    if args.dry_run:
        run_once(adapter, arms, args.runs, dry_run=True, log=screen, reverse_files=args.reverse_files)
    else:
        for _ in range(args.repeats):
            run_once(adapter, arms, args.runs, dry_run=False, log=screen, number=args.run,
                     reverse_files=args.reverse_files)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
