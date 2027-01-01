"""Parse and validate an agent's reply without executing any code."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .study import ALLOWED_FILES, HEADER_RE, Prompt

OPEN_FENCE = re.compile(r"```[A-Za-z0-9_+-]*")


@dataclass
class Checked:
    files: Dict[str, str] = field(default_factory=dict)
    destination: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    fenced: bool = False

    @property
    def valid(self) -> bool:
        return not self.errors


def _strip_outer_fence(lines: List[str]) -> Tuple[List[str], bool]:
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    if (len(non_empty) >= 2
            and OPEN_FENCE.fullmatch(lines[non_empty[0]].strip())
            and lines[non_empty[-1]].strip() == "```"):
        return lines[non_empty[0] + 1:non_empty[-1]], True
    return lines, False


def _body(lines: List[str]) -> Tuple[str, bool]:
    """A file's contents, without an outer code fence or a closing `---` line."""
    lines, fenced = _strip_outer_fence(lines)
    while lines and lines[-1].strip() in ("", "---"):
        lines = lines[:-1]
    return "\n".join(lines).strip("\n") + "\n", fenced


def _is_ellipsis_stub(fn: ast.FunctionDef) -> bool:
    return (
        len(fn.body) == 1
        and isinstance(fn.body[0], ast.Expr)
        and isinstance(fn.body[0].value, ast.Constant)
        and fn.body[0].value.value is Ellipsis
    )


def _is_trivial_body(fn: ast.FunctionDef) -> bool:
    stmts = fn.body
    if (stmts and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
    return False


def _extract_blocks(text: str) -> Tuple[Dict[str, str], bool, List[str]]:
    errors: List[str] = []
    lines, fenced = _strip_outer_fence(text.splitlines())

    files: Dict[str, str] = {}
    current: Optional[str] = None
    buf: List[str] = []
    preamble: List[str] = []

    for line in lines:
        match = HEADER_RE.match(line)
        if match:
            if current is not None:
                files[current], block_fenced = _body(buf)
                fenced = fenced or block_fenced
            name = match.group(1)
            if name in files:
                errors.append("duplicate file header: %s" % name)
            current = name
            buf = []
        elif current is None:
            if line.strip():
                preamble.append(line)
        else:
            buf.append(line)

    if current is not None:
        files[current], block_fenced = _body(buf)
        fenced = fenced or block_fenced

    if preamble:
        errors.append("unexpected text before first file header: %r" % preamble[0].strip()[:80])
    if not files:
        errors.append("no `--- <filename> ---` file blocks found")
    return files, fenced, errors


def check(prompt: Prompt, text: str) -> Checked:
    """Validate single-file reply, Python syntax, preserved stubs/docstrings, and real target body."""
    result = Checked()
    files, result.fenced, parse_errors = _extract_blocks(text)
    result.files = files
    if parse_errors:
        result.errors.extend(parse_errors)
        return result

    if len(files) != 1:
        result.errors.append("expected exactly 1 modified file, got %d (%s)" % (len(files), ", ".join(files)))
        return result

    name, src = next(iter(files.items()))
    if name not in ALLOWED_FILES:
        result.errors.append("unexpected file %r; expected one of %s" % (name, ", ".join(ALLOWED_FILES)))
        return result

    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        result.errors.append("%s: syntax error on line %s: %s" % (name, e.lineno, e.msg))
        return result

    expected_doc = prompt.existing_docstrings.get(name)
    actual_doc = ast.get_docstring(tree, clean=False)
    if expected_doc is not None and actual_doc != expected_doc:
        result.errors.append("%s: original module docstring was removed or altered" % name)

    fns_by_name = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for seed_fn in prompt.existing_functions.get(name, ()):
        if seed_fn not in fns_by_name:
            result.errors.append("%s: removed existing function `%s`" % (name, seed_fn))
        elif not _is_ellipsis_stub(fns_by_name[seed_fn]):
            result.errors.append("%s: altered existing stub `%s`" % (name, seed_fn))

    target = prompt.target_function
    if target not in fns_by_name:
        result.errors.append("%s: function `%s` was not defined at top level" % (name, target))
    elif _is_trivial_body(fns_by_name[target]):
        result.errors.append("%s: function `%s` has no real implementation body" % (name, target))

    if not result.errors:
        result.destination = name
    return result
