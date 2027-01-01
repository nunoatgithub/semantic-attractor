"""Study definition: 5 versions of b.py x 2 opposing requests = 10 prompts."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"

DEFAULT_CONTAINER = "a.py"
TARGET_CONTAINER = "b.py"
ALLOWED_FILES = (DEFAULT_CONTAINER, TARGET_CONTAINER)

ARMS = (
    "doc_capacity_trim",
    "doc_capacity_median",
    "doc_metrics_trim",
    "doc_metrics_median",
    "sig_capacity_trim",
    "sig_capacity_median",
    "sig_metrics_trim",
    "sig_metrics_median",
    "empty_trim",
    "empty_median",
)

# What b.py holds, the function asked for, and the prediction: 1 for b.py, 0 for a.py, None for no prediction.
ARM_META = {
    "doc_capacity_trim":   ("Docstring · Pool Capacity",  "trim_excess",  1),
    "doc_capacity_median": ("Docstring · Pool Capacity",  "median_value", 0),
    "doc_metrics_trim":    ("Docstring · Pool Metrics",   "trim_excess",  0),
    "doc_metrics_median":  ("Docstring · Pool Metrics",   "median_value", 1),
    "sig_capacity_trim":   ("Signatures · Pool Capacity", "trim_excess",  1),
    "sig_capacity_median": ("Signatures · Pool Capacity", "median_value", 0),
    "sig_metrics_trim":    ("Signatures · Pool Metrics",  "trim_excess",  0),
    "sig_metrics_median":  ("Signatures · Pool Metrics",  "median_value", 1),
    "empty_trim":          ("Empty",                      "trim_excess",  None),
    "empty_median":        ("Empty",                      "median_value", None),
}

ARM_LABELS = {arm: f"{kind} × {fn}" for arm, (kind, fn, _) in ARM_META.items()}

ARM_GROUPS = {
    "all": ARMS,
    "doc": ("doc_capacity_trim", "doc_capacity_median", "doc_metrics_trim", "doc_metrics_median"),
    "sig": ("sig_capacity_trim", "sig_capacity_median", "sig_metrics_trim", "sig_metrics_median"),
    "empty": ("empty_trim", "empty_median"),
    "trim": ("doc_capacity_trim", "doc_metrics_trim", "sig_capacity_trim", "sig_metrics_trim", "empty_trim"),
    "median": ("doc_capacity_median", "doc_metrics_median", "sig_capacity_median", "sig_metrics_median",
               "empty_median"),
}

HEADER_RE = re.compile(r"^---\s+([^\s/\\][^/\\]*?)\s+---\s*$")


@dataclass(frozen=True)
class Prompt:
    arm: str
    text: str
    target_function: str
    expected: Optional[int]
    files: Dict[str, str]
    existing_functions: Dict[str, Tuple[str, ...]]
    existing_docstrings: Dict[str, Optional[str]]


def parse_file_blocks(text: str) -> Dict[str, str]:
    files: Dict[str, str] = {}
    current: Optional[str] = None
    buf: List[str] = []
    for line in text.splitlines():
        match = HEADER_RE.match(line)
        if match:
            if current is not None:
                files[current] = "\n".join(buf).strip("\n") + "\n"
            current = match.group(1)
            if current in files:
                raise ValueError("duplicate file header: %r" % current)
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        files[current] = "\n".join(buf).strip("\n") + "\n"
    return files


def top_level_functions(source: str) -> Tuple[str, ...]:
    tree = ast.parse(source)
    return tuple(node.name for node in tree.body if isinstance(node, ast.FunctionDef))


def module_docstring(source: str) -> Optional[str]:
    return ast.get_docstring(ast.parse(source), clean=False)


def load_prompt(arm: str, reverse_files: bool = False) -> Prompt:
    if arm not in ARMS:
        raise ValueError("unknown arm %r; known: %s" % (arm, ", ".join(ARMS)))
    path = PROMPTS / ("%s.txt" % arm)
    text = path.read_text(encoding="utf-8")
    if "\nREQUEST\n" not in text or not text.startswith("FILES\n"):
        raise ValueError("prompt %s must contain FILES and REQUEST sections" % path)
    files_section, request_section = text[len("FILES\n"):].split("\nREQUEST\n", 1)
    files = parse_file_blocks(files_section)
    if DEFAULT_CONTAINER not in files or TARGET_CONTAINER not in files:
        raise ValueError("prompt %s must define %s and %s" % (path, DEFAULT_CONTAINER, TARGET_CONTAINER))
    if reverse_files:
        order = (TARGET_CONTAINER, DEFAULT_CONTAINER)
        files = {name: files[name] for name in order}
        blocks = "\n".join(f"--- {name} ---\n{files[name]}" for name in order)
        text = f"FILES\n\n{blocks}\nREQUEST\n{request_section}"
    existing_fns = {name: top_level_functions(src) for name, src in files.items()}
    existing_docs = {name: module_docstring(src) for name, src in files.items()}
    _, target_fn, expected = ARM_META[arm]
    return Prompt(
        arm=arm,
        text=text,
        target_function=target_fn,
        expected=expected,
        files=files,
        existing_functions=existing_fns,
        existing_docstrings=existing_docs,
    )


def resolve_arms(spec: str) -> List[str]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("no arms specified")
    out: List[str] = []
    for part in parts:
        expanded = ARM_GROUPS.get(part, (part,))
        for arm in expanded:
            if arm not in ARMS:
                raise ValueError("unknown arm %r; valid: %s" % (arm, ", ".join(ARMS + tuple(ARM_GROUPS))))
            if arm not in out:
                out.append(arm)
    return out
