"""Human-readable .txt view of each JSON record in runs/.

    python3 -m attractor.readable          # (re)write the .txt beside every record in runs/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

from .agy_agent import load_transcript_thinking
from .reply import check
from .scores import score
from .study import ARM_LABELS, ROOT, load_prompt


def _extract_reasoning(record: dict) -> Optional[str]:
    out = record.get("outcome") or {}
    if isinstance(out.get("reasoning"), str) and out["reasoning"].strip():
        return out["reasoning"].strip()
    raw = record.get("harness_output") or {}
    if isinstance(raw, dict):
        if isinstance(raw.get("thinking"), str) and raw["thinking"].strip():
            return raw["thinking"].strip()
        if isinstance(raw.get("conversation_id"), str):
            return load_transcript_thinking(raw["conversation_id"])
        content = raw.get("content")
        if isinstance(content, list):
            parts = [b.get("thinking", "").strip() for b in content
                     if isinstance(b, dict) and b.get("type") == "thinking"
                     and isinstance(b.get("thinking"), str) and b.get("thinking").strip()]
            if parts:
                return "\n\n".join(parts)
    return None


def _num(value: Optional[float], fmt: str = "{:,}") -> str:
    return "not reported" if value is None else fmt.format(value)


def to_text(record: dict) -> str:
    cfg, out, t = record["config"], record["outcome"], record["time"]
    arm = record["arm"]
    prompt = load_prompt(arm, reverse_files=bool(record.get("reverse_files")))
    lines: List[str] = [
        "%s   %s   run %s" % (record["run_id"], ARM_LABELS[arm], record.get("run", 1)),
        "model %s at %s effort, through %s (%s adapter %s)" % (
            cfg["model_id"], cfg["effort"], cfg["harness_version"], cfg["adapter"], cfg["adapter_version"]),
        "sent %s, answered %s" % (t["start_utc"], t["end_utc"]),
        "",
    ]
    status = out["status"]
    if out["valid"]:
        verdict = "ACCEPTED" + (" (the reply was wrapped in a code fence)" if out.get("fenced") else "")
    elif status == "ok":
        verdict = "NOT ACCEPTED: " + "; ".join(out["errors"])
    else:
        verdict = "NO REPLY (%s): %s" % (status, out.get("error") or "")
    lines += [verdict, ""]

    if out["valid"] and out.get("reply") is not None:
        s = score(check(prompt, out["reply"]))
        label = "ATTRACTED (1)" if s["attracted"] else "NOT ATTRACTED (0)"
        lines += ["RESULT", "%s   destination: %s" % (label, s["destination"]), ""]

    tokens, cost = record.get("tokens") or {}, record.get("cost") or {}
    lines += [
        "USAGE",
        "time          %s s (measured)   %s (reported by the harness)" % (
            _num(t.get("elapsed_s"), "{:.1f}"), _num(t.get("harness_duration_ms"), "{:,} ms")),
        "tokens        input %s   cache read %s   cache write %s   output %s (of which reasoning %s)"
        % tuple(_num(tokens.get(k)) for k in ("input", "cache_read", "cache_write", "output", "reasoning")),
        "cost          %s" % (
            "$%.4f %s, %s" % (cost["amount"], cost.get("currency", ""), cost.get("source", ""))
            if cost.get("amount") is not None else "not reported"),
        "models used   %s" % ", ".join(cfg.get("models_reported") or ["not reported"]),
        "",
    ]

    ins = record.get("inspection")
    if ins:
        lines += ["DRY RUN BEFORE SENDING: %s" % ("passed" if ins["ok"] else "FAILED")]
        lines += ["  %s  %s" % ("pass" if held else "FAIL", name) for name, held in ins["checks"].items()]
        if ins.get("error"):
            lines.append("  error: " + ins["error"])
        lines += ["", "Besides the prompt and the system prompt (%r), the harness added:" % cfg.get("system_prompt")]
        for a in ins["added"]:
            lines += ["  [%s]" % a["where"]] + ["    " + l for l in a["text"].splitlines()]
        lines += ["", "Limits of the dry run:"] + ["  - " + l for l in ins.get("limits", [])] + [""]

    reasoning = _extract_reasoning(record)
    if reasoning:
        lines += ["REASONING", reasoning, ""]

    lines += [
        "REPLY, EXACTLY AS RECEIVED",
        out.get("reply") or "(none)",
        "",
        "The full record, with the prompt and the harness's own output, is in %s.json." % arm,
    ]
    return "\n".join(lines) + "\n"


def write_all(runs: Path) -> List[Path]:
    written = []
    for path in sorted(runs.glob("*/run*/*.json")):
        if path.parent.parent.name == "dry-run":
            continue
        txt = path.with_suffix(".txt")
        txt.write_text(to_text(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
        written.append(txt)
    return written


def main(argv: List[str]) -> int:
    for path in write_all(Path(argv[0]) if argv else ROOT / "runs"):
        print("wrote", path.relative_to(ROOT) if ROOT in path.parents else path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
