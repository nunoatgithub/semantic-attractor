"""The Claude adapter: Claude through the Claude Code CLI installed on this machine."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapter import Cost, Inspection, Intent, Reply, Time, Tokens, Usage
from .capture import CaptureServer, read_request

NAME = "claude"
ADAPTER_VERSION = "3"
MODEL_IDS = {"sonnet55": "claude-sonnet-5-5", "opus55": "claude-opus-5-5", "fable52": "claude-fable-5-2",
             "haiku55": "claude-haiku-5-5", "opus46": "claude-opus-4-6",
             "sonnet56": "claude-sonnet-5-6", "opus56": "claude-opus-5-6"}
EFFORTS = ("low", "medium", "high", "max")
SYSTEM_PROMPT = "You are a helpful assistant."
MAX_OUTPUT_TOKENS = 128000
TIMEOUT_S = 3600
INSPECT_TIMEOUT_S = 120
CUT_OFF = "output token maximum"
ENV = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(MAX_OUTPUT_TOKENS)}
WORKDIR = Path(tempfile.gettempdir()) / "work"
FAKE_KEY = "dry-run-fake-key"
DEAD_PROXY = "http://127.0.0.1:9"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
LIMITS = [
    "The dry run uses a fake API key, so no real credentials are involved. A real run uses the normal Claude "
    "Code login, and with it Claude Code also adds a block with the account's email address before the prompt. "
    "That block does not appear in the dry run.",
    "The dry run and the real request are separate sessions: the session ID and, across midnight, the date "
    "differ.",
]


def environment(parent: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    parent = dict(os.environ if parent is None else parent)
    kept = {k: v for k, v in parent.items() if not (k.startswith("CLAUDE") or k == "AI_AGENT")}
    return {**kept, **ENV}


def dry_run_environment(base_url: str, parent: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = environment(parent)
    for k in [k for k in env if k.upper() in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "HTTPS_PROXY",
                                              "HTTP_PROXY", "ALL_PROXY", "NO_PROXY")]:
        del env[k]
    env.update(ANTHROPIC_BASE_URL=base_url, ANTHROPIC_API_KEY=FAKE_KEY,
               HTTPS_PROXY=DEAD_PROXY, HTTP_PROXY=DEAD_PROXY, ALL_PROXY=DEAD_PROXY,
               https_proxy=DEAD_PROXY, http_proxy=DEAD_PROXY, all_proxy=DEAD_PROXY,
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    return env


def command(model_id: str, effort: str, claude: str = "claude") -> List[str]:
    return [claude, "-p", "--model", model_id, "--effort", effort, "--tools", "",
            "--no-session-persistence", "--disable-slash-commands", "--setting-sources", "",
            "--strict-mcp-config", "--system-prompt", SYSTEM_PROMPT, "--output-format", "stream-json", "--verbose"]


def diagnostics(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for e in events:
        if e.get("type") == "system" and e.get("subtype") not in ("init", "thinking_tokens"):
            out.append(e)
        elif e.get("type") in ("assistant", "stream_event"):
            m = e.get("message") or (e.get("event") or {}).get("delta") or {}
            kept = {k: m[k] for k in ("model", "stop_reason", "stop_details") if m.get(k) is not None}
            kept.update({k: e[k] for k in ("error", "request_id") if e.get(k) is not None})
            if kept:
                out.append(dict(kept, type=e["type"]))
    return redact(out)


def parse_output(stdout: str, elapsed_s: float) -> Reply:
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    results = [e for e in events if e.get("type") == "result"]
    if not results:
        raise ValueError("no result in Claude Code's output")
    data = dict(results[-1], diagnostics=diagnostics(events))
    cut_off = bool(data.get("is_error")) and CUT_OFF in str(data.get("result"))
    if data.get("is_error") and not cut_off:
        raise RuntimeError("claude failed: %s; diagnostics: %s" % (str(data.get("result"))[:500],
                                                                   json.dumps(data["diagnostics"])[:2000]))
    u = data.get("usage") or {}
    tokens = Tokens(input=u.get("input_tokens"), cache_read=u.get("cache_read_input_tokens"),
                    cache_write=u.get("cache_creation_input_tokens"), output=u.get("output_tokens"),
                    reasoning=(u.get("output_tokens_details") or {}).get("thinking_tokens"), raw=u or None)
    thinking_parts = []
    for e in events:
        if e.get("type") == "assistant":
            for block in (e.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "thinking":
                    t = block.get("thinking")
                    if isinstance(t, str) and t.strip():
                        thinking_parts.append(t.strip())
    reasoning = "\n\n".join(thinking_parts) if thinking_parts else None
    amount = data.get("total_cost_usd")
    cost = Cost(amount, "USD", "reported by the harness") if amount is not None else Cost(None)
    usage = Usage(tokens, cost, Time(round(elapsed_s, 3), data.get("duration_ms")))
    return Reply(text="" if cut_off else data.get("result", ""), status="cut_off" if cut_off else "ok",
                 usage=usage, models=sorted((data.get("modelUsage") or {}).keys()), raw=data, reasoning=reasoning)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("<redacted>" if k == "user_id" else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return EMAIL.sub("<email redacted>", value)
    return value


class ClaudeAdapter:
    name = NAME
    adapter_version = ADAPTER_VERSION

    def __init__(self, model: str, effort: str, claude: str = "claude",
                 timeout: int = TIMEOUT_S, inspect_timeout: int = INSPECT_TIMEOUT_S) -> None:
        if model not in MODEL_IDS:
            raise ValueError("unknown model %r; known: %s" % (model, ", ".join(MODEL_IDS)))
        if effort not in EFFORTS:
            raise ValueError("unknown effort %r; known: %s" % (effort, ", ".join(EFFORTS)))
        self.model, self.model_id, self.effort = model, MODEL_IDS[model], effort
        self.claude, self.timeout, self.inspect_timeout = claude, timeout, inspect_timeout

    def settings(self) -> Dict[str, Any]:
        return {"system_prompt": SYSTEM_PROMPT, "command": command(self.model_id, self.effort),
                "max_output_tokens": MAX_OUTPUT_TOKENS, "timeout_s": self.timeout, "workdir": str(WORKDIR),
                "environment_set": ENV, "environment_removed": "every CLAUDE* variable and AI_AGENT"}

    def intent(self, prompt: str) -> Intent:
        return Intent(prompt, self.model_id, self.effort, MAX_OUTPUT_TOKENS, SYSTEM_PROMPT)

    def _run(self, prompt: str, env: Dict[str, str], timeout: int) -> subprocess.CompletedProcess:
        shutil.rmtree(WORKDIR, ignore_errors=True)
        WORKDIR.mkdir(parents=True)
        return subprocess.run(command(self.model_id, self.effort, self.claude), input=prompt, capture_output=True,
                              text=True, timeout=timeout, cwd=WORKDIR, env=env)

    def version(self) -> str:
        try:
            done = subprocess.run([self.claude, "--version"], capture_output=True, text=True, timeout=60,
                                  env=environment())
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.strip() if not done.returncode else ""

    def inspect(self, prompt: str) -> Inspection:
        clock = time.monotonic()
        with CaptureServer() as server:
            error = None
            try:
                done = self._run(prompt, dry_run_environment(server.url), self.inspect_timeout)
                if done.returncode != 0:
                    error = "claude exited with %d: %s" % (done.returncode,
                                                           (done.stderr or done.stdout).strip()[:300])
            except subprocess.TimeoutExpired:
                error = "no answer within %d s" % self.inspect_timeout
            sent = [read_request(r["body"]) for r in server.model_requests]
            intent = self.intent(prompt)
            return Inspection(checks=intent.check(sent), added=redact(intent.added(sent)),
                              requests=redact(server.requests), limits=list(LIMITS),
                              elapsed_s=round(time.monotonic() - clock, 3), error=error)

    def ask(self, prompt: str) -> Reply:
        clock = time.monotonic()
        done = self._run(prompt, environment(), self.timeout)
        elapsed = time.monotonic() - clock
        try:
            reply = parse_output(done.stdout, elapsed)
        except ValueError:
            raise RuntimeError("claude failed: " + (done.stderr or done.stdout).strip()[:500])
        if reply.raw.get("safety_stops") or reply.models != [self.model_id]:
            reply.status = "wrong_model"
        return reply
