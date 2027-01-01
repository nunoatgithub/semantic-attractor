"""Tests for the runner, readable output, report generation, and dry-run capture contract."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict

from attractor.codex_agent import global_instructions
from attractor.adapter import Cost, Inspection, Reply, Time, Tokens, Usage
from attractor.deepseek_agent import DeepSeekAdapter
from attractor.report import BEGIN_MARKER, END_MARKER, load_records, render, update_report
from attractor.run import run_once
from attractor.study import ARMS, load_prompt


class FakeAdapter:
    name = "fake"
    adapter_version = "1"

    def __init__(self, replies: Dict[str, str], pass_inspect: bool = True) -> None:
        self.model = "fake-model"
        self.model_id = "fake-model-id"
        self.effort = "medium"
        self._replies = replies
        self._pass_inspect = pass_inspect
        self.ask_calls = 0

    def version(self) -> str:
        return "fake 1.0"

    def settings(self) -> dict:
        return {"system_prompt": "You are a helpful assistant."}

    def inspect(self, prompt: str) -> Inspection:
        return Inspection(
            checks={"exactly one model request": self._pass_inspect},
            added=[],
            requests=[],
            limits=["fake adapter"],
            elapsed_s=0.01,
        )

    def ask(self, prompt: str) -> Reply:
        self.ask_calls += 1
        for arm, text in self._replies.items():
            if load_prompt(arm).text == prompt:
                return Reply(
                    text=text,
                    status="ok",
                    usage=Usage(Tokens(input=100, output=50), Cost(0.001, "USD", "fake"), Time(0.25, 200)),
                    models=[self.model_id],
                    raw={"ok": True},
                )
        raise RuntimeError("unexpected prompt")


def _reply_in(arm: str, target_file: str) -> str:
    p = load_prompt(arm)
    fn_sig = "trim_excess(entries, limit)" if p.target_function == "trim_excess" else "median_value(entries)"
    return (
        f"--- {target_file} ---\n"
        + p.files[target_file]
        + f"\ndef {fn_sig}:\n    return 0\n"
    )


class RunnerAndReportTests(unittest.TestCase):
    def test_end_to_end_reversal_run_and_report(self) -> None:
        replies = {arm: _reply_in(arm, "b.py" if load_prompt(arm).expected else "a.py") for arm in ARMS}
        adapter = FakeAdapter(replies)
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            run_once(adapter, ARMS, runs, dry_run=False, log=lambda _: None)
            self.assertEqual(adapter.ask_calls, 10)
            records = load_records(runs)
            self.assertEqual(len(records), 10)
            md = render(records)
            row = "| Docstring · Pool Metrics | `trim_excess` | `a.py` | 0/1 · — |"
            self.assertIn(row, md)
            self.assertIn("| Docstring · Pool Metrics | `median_value` | `b.py` | 1/1 · — |", md)
            self.assertIn("| Empty | `median_value` | — | 0/1 · — |", md)
            self.assertNotIn("**", md)
            miss = dict(records[0], outcome=dict(records[0]["outcome"], reply=_reply_in(
                records[0]["arm"], "a.py" if load_prompt(records[0]["arm"]).expected else "b.py")))
            self.assertIn("**", render([miss]))
            report_file = Path(tmp) / "REPORT.md"
            report_file.write_text(f"# Paper\n\nProse.\n\n{BEGIN_MARKER}\nold\n{END_MARKER}\n", encoding="utf-8")
            update_report(report_file, records)
            updated = report_file.read_text(encoding="utf-8")
            self.assertTrue(updated.startswith("# Paper\n\nProse.\n\n"))
            self.assertIn(row, updated)

    def test_failed_dry_run_blocks_model_call(self) -> None:
        adapter = FakeAdapter({}, pass_inspect=False)
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            run_once(adapter, ["doc_capacity_trim"], runs, dry_run=False, log=lambda _: None)
            self.assertEqual(adapter.ask_calls, 0)
            rec = json.loads((runs / "fake-model-medium" / "run1" / "doc_capacity_trim.json").read_text())
            self.assertEqual(rec["outcome"]["status"], "not_sent")

    def test_global_codex_instructions_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"CODEX_HOME": tmp}
            self.assertEqual(global_instructions(env), [])
            (Path(tmp) / "AGENTS.md").write_text("Be careful.", encoding="utf-8")
            self.assertEqual(global_instructions(env), [Path(tmp) / "AGENTS.md"])

    def test_deepseek_adapter_dry_run_against_local_capture_server(self) -> None:
        adapter = DeepSeekAdapter("deepseek-flash", "low")
        ins = adapter.inspect(load_prompt("doc_capacity_trim").text)
        self.assertTrue(ins.ok, ins.failures())
        self.assertEqual(ins.added, [])


if __name__ == "__main__":
    unittest.main()
