"""Write the table of every trial, from the saved records in runs/, into the appendix of REPORT.md.

    python3 -m attractor.report
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .reply import check
from .study import ALLOWED_FILES, ARM_META, ARMS, DEFAULT_CONTAINER, ROOT, TARGET_CONTAINER, load_prompt

BEGIN_MARKER = "<!-- BEGIN APPENDIX -->"
END_MARKER = "<!-- END APPENDIX -->"


def load_records(runs: Path) -> List[dict]:
    records = []
    for path in sorted(runs.glob("*/run*/*.json")):
        if path.parent.parent.name == "dry-run":
            continue
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def destination(rec: dict) -> str:
    """The file the new function landed in, or why there is none."""
    out = rec["outcome"]
    if out["status"] != "ok" or out.get("reply") is None:
        return out["status"]
    checked = check(load_prompt(rec["arm"], reverse_files=bool(rec.get("reverse_files"))), out["reply"])
    return checked.destination if checked.valid else "invalid"


def _count(found: Counter) -> str:
    """How many of the usable replies landed in the attractor."""
    usable = sum(found[name] for name in ALLOWED_FILES)
    return "%d/%d" % (found[TARGET_CONTAINER], usable) if usable else "—"


def _cell(last: Counter, first: Counter, expected: Optional[str]) -> str:
    text = "%s · %s" % (_count(last), _count(first))
    against = expected and any(found[name] for found in (last, first) for name in ALLOWED_FILES if name != expected)
    return "**%s**" % text if against else text


def render(records: List[dict]) -> str:
    """One row per prompt, one column per model and effort: landings in the attractor, shown last · shown first."""
    if not records:
        return "No runs recorded yet.\n"
    found: Dict[str, Dict[tuple, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for rec in records:
        cfg = "%s-%s" % (rec["config"]["model"], rec["config"]["effort"])
        found[cfg][rec["arm"], bool(rec.get("reverse_files"))][destination(rec)] += 1

    configs = sorted(found)
    lines = [
        "| The attractor | Asked for | Predicted | %s |" % " | ".join(configs),
        "|---|---|---|%s" % ("---|" * len(configs)),
    ]
    for arm in ARMS:
        attractor, function, attracted = ARM_META[arm]
        expected = {1: TARGET_CONTAINER, 0: DEFAULT_CONTAINER, None: None}[attracted]
        predicted = "`%s`" % expected if expected else "—"
        cells = " | ".join(_cell(found[cfg][arm, False], found[cfg][arm, True], expected) for cfg in configs)
        lines.append("| %s | `%s` | %s | %s |" % (attractor, function, predicted, cells))
    return "\n".join(lines) + "\n"


def update_report(report_path: Path, records: List[dict]) -> None:
    body = render(records).rstrip()
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        if BEGIN_MARKER in existing and END_MARKER in existing:
            before, rest = existing.split(BEGIN_MARKER, 1)
            _, after = rest.split(END_MARKER, 1)
            updated = before + BEGIN_MARKER + "\n\n" + body + "\n\n" + END_MARKER + after
            report_path.write_text(updated, encoding="utf-8")
            return
    report_path.write_text(
        "# Every trial\n\n" + BEGIN_MARKER + "\n\n" + body + "\n\n" + END_MARKER + "\n",
        encoding="utf-8",
    )


def main(argv: List[str]) -> int:
    runs = Path(argv[0]) if argv else ROOT / "runs"
    out = ROOT / "REPORT.md"
    update_report(out, load_records(runs))
    print("updated", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
