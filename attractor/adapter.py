"""The adapter contract: what every agent adapter provides, whatever harness it drives.

An adapter sends one prompt to one model through one harness. It must offer:

- name, model_id, effort      what it drives, as recorded in every record;
- version()                   the harness version, asked again before every request;
- inspect(prompt)             a dry run: run the harness exactly as ask() would, but against a local stand-in
                              for the model's API, with no real credentials and no model call, and report
                              what the harness sent. The runner inspects before every real request and does
                              not send a prompt whose inspection fails;
- ask(prompt)                 send the prompt once and return the reply with its Usage: token counts, cost and
                              time. Every adapter fills every field, or sets it to None where its harness does
                              not report it, and says where each number comes from.

The checks on an inspection are the same for every adapter (see Intent). Each adapter reads its own harness's
requests into an Intent-shaped summary, so a new harness needs a stand-in for its API and that reading, nothing
else.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from typing import Protocol
except ImportError:                                  # Python 3.7
    Protocol = object                                # type: ignore


@dataclass
class Tokens:
    """Token counts for one request, None where the harness does not report them.

    input excludes cache reads and writes; output includes reasoning, which is also given on its own.
    """
    input: Optional[int] = None
    cache_read: Optional[int] = None
    cache_write: Optional[int] = None
    output: Optional[int] = None
    reasoning: Optional[int] = None
    raw: Optional[Dict[str, Any]] = None             # the harness's own usage fields, unchanged


@dataclass
class Cost:
    amount: Optional[float]                          # None when neither reported nor estimable
    currency: str = "USD"
    source: str = "not reported"                     # 'reported by the harness', 'estimated: <rates and date>' or 'not reported'


@dataclass
class Time:
    elapsed_s: float                                 # measured by the adapter: from starting the harness to having its reply
    harness_duration_ms: Optional[int] = None        # the harness's own figure, when it gives one


@dataclass
class Usage:
    tokens: Tokens
    cost: Cost
    time: Time


@dataclass
class Reply:
    text: str
    status: str                                      # 'ok', 'cut_off' or 'wrong_model'
    usage: Usage
    models: List[str] = field(default_factory=list)  # the model IDs the harness reports having used
    raw: Dict[str, Any] = field(default_factory=dict)  # the harness's own output, unchanged
    reasoning: Optional[str] = None                  # model reasoning / thought summary, when available


@dataclass
class Sent:
    """One model request, as the adapter reads it from its harness's API format."""
    model: Optional[str]
    effort: Optional[str]
    output_limit: Optional[int]
    tools: int                                       # how many tools the request offers the model
    system: List[str]                                # system text, in order
    messages: List[Dict[str, str]]                   # {'role': ..., 'text': ...} for every text part, in order
    tool_names: List[str] = field(default_factory=list)  # declared tool names, when reported by the reader


@dataclass
class Intent:
    """What the study means to send."""
    prompt: str
    model: str
    effort: str
    output_limit: Optional[int]                      # None requires the provider default
    system_prompt: str
    allowed_tools: Tuple[str, ...] = ()              # opt-in tool names tolerated as documented harness quirks

    def check(self, sent: List[Sent]) -> Dict[str, bool]:
        one = sent[0] if len(sent) == 1 else None
        user = [m["text"] for m in one.messages if m["role"] == "user"] if one else []
        limit = ("output limit is the provider default" if self.output_limit is None
                 else "output limit is %d" % self.output_limit)
        if self.allowed_tools:
            tool_label = "no tools except %s" % ", ".join(self.allowed_tools)
            tools_ok = (bool(one) and one.tools == len(one.tool_names)
                        and set(one.tool_names) <= set(self.allowed_tools))
        else:
            tool_label = "no tools"
            tools_ok = bool(one) and one.tools == 0
        return {
            "exactly one model request": len(sent) == 1,
            "model is %s" % self.model: bool(one) and one.model == self.model,
            "effort is %s" % self.effort: bool(one) and one.effort == self.effort,
            limit: bool(one) and one.output_limit == self.output_limit,
            tool_label: tools_ok,
            "the prompt is sent verbatim as user text": self.prompt in user,
            "the system prompt is included": bool(one) and self.system_prompt in one.system,
        }

    def added(self, sent: List[Sent]) -> List[Dict[str, str]]:
        """Every text the harness sends besides the prompt and the system prompt."""
        out: List[Dict[str, str]] = []
        for s in sent:
            out += [{"where": "system", "text": t} for t in s.system if t != self.system_prompt]
            out += [{"where": m["role"], "text": m["text"]} for m in s.messages
                    if not (m["role"] == "user" and m["text"] == self.prompt)]
            if self.allowed_tools:
                out += [{"where": "tools", "text": name} for name in s.tool_names]
        return out


@dataclass
class Inspection:
    """The outcome of a dry run."""
    checks: Dict[str, bool]                          # all must hold before the prompt is sent for real
    added: List[Dict[str, str]]                      # what the harness adds besides the prompt and system prompt
    requests: List[Dict[str, Any]]                   # every request the harness made; credentials never kept
    limits: List[str]                                # how this adapter's dry run may differ from a real request
    elapsed_s: float = 0.0                           # how long the dry run took
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.checks) and all(self.checks.values())

    def failures(self) -> List[str]:
        return ([self.error] if self.error else []) + [name for name, held in self.checks.items() if not held]

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "error": self.error, "elapsed_s": self.elapsed_s, "checks": self.checks,
                "added": self.added, "limits": self.limits, "requests": self.requests}


class Adapter(Protocol):
    name: str
    adapter_version: str
    model: str                                       # short name, e.g. sonnet55
    model_id: str
    effort: str

    def version(self) -> str: ...

    def inspect(self, prompt: str) -> Inspection: ...

    def ask(self, prompt: str) -> Reply: ...

    def settings(self) -> Dict[str, Any]: ...        # everything else to record about how requests are made
