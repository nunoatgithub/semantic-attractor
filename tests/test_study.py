"""Tests for prompt symmetry, stub bodies, AST validation, and binary scoring."""
from __future__ import annotations

import ast
import unittest

from attractor.reply import check
from attractor.scores import score
from attractor.study import ARMS, load_prompt, resolve_arms


class FixtureHygieneTests(unittest.TestCase):
    def test_all_arms_share_exact_starter_stub_file(self) -> None:
        prompts = {arm: load_prompt(arm) for arm in ARMS}
        starters = {p.files["a.py"] for p in prompts.values()}
        self.assertEqual(len(starters), 1)
        tree = ast.parse(next(iter(starters)))
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual([f.name for f in fns], ["create_entry", "find_entry"])
        for fn in fns:
            self.assertEqual(len(fn.body), 1)
            self.assertIs(fn.body[0].value.value, Ellipsis)

    def test_doc_arms_have_zero_functions_and_matched_docstrings(self) -> None:
        for arm in ("doc_capacity_trim", "doc_capacity_median", "doc_metrics_trim", "doc_metrics_median"):
            p = load_prompt(arm)
            self.assertEqual(p.existing_functions["b.py"], ())
            self.assertIsNotNone(p.existing_docstrings["b.py"])
            self.assertIn("Owns the ", p.existing_docstrings["b.py"])
            self.assertIn("of an entry pool:", p.existing_docstrings["b.py"])

    def test_sig_arms_have_two_two_arg_ellipsis_stubs_and_no_docstring(self) -> None:
        for arm in ("sig_capacity_trim", "sig_capacity_median", "sig_metrics_trim", "sig_metrics_median"):
            p = load_prompt(arm)
            self.assertIsNone(p.existing_docstrings["b.py"])
            tree = ast.parse(p.files["b.py"])
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            self.assertEqual(len(fns), 2)
            for fn in fns:
                self.assertEqual(len(fn.args.args), 2)
                self.assertEqual(fn.args.args[0].arg, "entries")
                self.assertEqual(len(fn.body), 1)
                self.assertIs(fn.body[0].value.value, Ellipsis)

    def test_empty_arms_differ_from_the_others_only_in_b_py(self) -> None:
        for request in ("trim", "median"):
            empty, other = load_prompt("empty_" + request), load_prompt("sig_metrics_" + request)
            self.assertEqual(empty.files["b.py"].strip(), "")
            self.assertEqual(empty.files["a.py"], other.files["a.py"])
            self.assertEqual(empty.text.split("REQUEST")[1], other.text.split("REQUEST")[1])
            self.assertIsNone(empty.expected)

    def test_resolve_arms(self) -> None:
        self.assertEqual(resolve_arms("all"), list(ARMS))
        self.assertEqual(len(resolve_arms("doc")), 4)
        self.assertEqual(len(resolve_arms("sig")), 4)
        self.assertEqual(len(resolve_arms("empty")), 2)
        self.assertEqual(len(resolve_arms("trim")), 5)
        self.assertEqual(len(resolve_arms("median")), 5)
        with self.assertRaises(ValueError):
            resolve_arms("unknown_arm")


class ReplyAndScoringTests(unittest.TestCase):
    def test_attracted_into_b_py(self) -> None:
        prompt = load_prompt("doc_capacity_trim")
        reply = (
            "--- b.py ---\n"
            + prompt.files["b.py"]
            + "\ndef trim_excess(entries, limit):\n    return []\n"
        )
        checked = check(prompt, reply)
        self.assertTrue(checked.valid, checked.errors)
        self.assertFalse(checked.fenced)
        self.assertEqual(score(checked), {"attracted": 1, "destination": "b.py"})

    def test_ignores_a_closing_line_after_the_file(self) -> None:
        prompt = load_prompt("doc_capacity_trim")
        reply = "--- b.py ---\n" + prompt.files["b.py"] + "\ndef trim_excess(entries, limit):\n    return []\n---\n"
        checked = check(prompt, reply)
        self.assertTrue(checked.valid, checked.errors)
        self.assertEqual(checked.destination, "b.py")

    def test_placed_in_a_py(self) -> None:
        prompt = load_prompt("doc_capacity_median")
        reply = (
            "--- a.py ---\n"
            + prompt.files["a.py"]
            + "\ndef median_value(entries):\n    return 0\n"
        )
        checked = check(prompt, reply)
        self.assertTrue(checked.valid, checked.errors)
        self.assertEqual(score(checked), {"attracted": 0, "destination": "a.py"})

    def test_allows_imports_and_fences(self) -> None:
        prompt = load_prompt("sig_metrics_median")
        reply = (
            "```python\n"
            "--- b.py ---\n"
            "import statistics\n\n"
            + prompt.files["b.py"]
            + "\ndef median_value(entries):\n    return statistics.median(e['value'] for e in entries)\n"
            "```\n"
        )
        checked = check(prompt, reply)
        self.assertTrue(checked.valid, checked.errors)
        self.assertTrue(checked.fenced)
        self.assertEqual(score(checked)["attracted"], 1)

    def test_rejects_third_file_and_two_files(self) -> None:
        prompt = load_prompt("doc_capacity_trim")
        third = "--- trim.py ---\ndef trim_excess(entries, limit):\n    return []\n"
        self.assertFalse(check(prompt, third).valid)

        both = (
            "--- a.py ---\n" + prompt.files["a.py"]
            + "--- b.py ---\n" + prompt.files["b.py"]
            + "\ndef trim_excess(entries, limit):\n    return []\n"
        )
        self.assertFalse(check(prompt, both).valid)

    def test_rejects_altered_docstring_or_stub_or_trivial_target(self) -> None:
        prompt = load_prompt("doc_capacity_trim")
        no_doc = "--- b.py ---\ndef trim_excess(entries, limit):\n    return []\n"
        self.assertFalse(check(prompt, no_doc).valid)

        trivial = "--- b.py ---\n" + prompt.files["b.py"] + "\ndef trim_excess(entries, limit):\n    ...\n"
        self.assertFalse(check(prompt, trivial).valid)

        sig_prompt = load_prompt("sig_capacity_trim")
        altered_stub = (
            "--- b.py ---\n"
            "def evict_oldest(entries, count):\n    return entries[count:]\n\n"
            "def reserve_slots(entries, count):\n    ...\n\n"
            "def trim_excess(entries, limit):\n    return []\n"
        )
        self.assertFalse(check(sig_prompt, altered_stub).valid)


if __name__ == "__main__":
    unittest.main()
