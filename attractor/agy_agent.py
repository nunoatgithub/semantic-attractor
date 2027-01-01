"""The Antigravity adapter: Gemini models through the Antigravity CLI (`agy`) installed on this machine."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .adapter import Cost, Inspection, Intent, Reply, Time, Tokens, Usage
from .capture import CaptureServer, REPLY_TEXT, read_gemini_request

NAME = "agy"
ADAPTER_VERSION = "1"
MODEL_IDS = {
    "neon": "gemini-4-neon",
    "carbon": "gemini-4-carbon",
    "helium": "gemini-helium",
    "hydrogen": "gemini-4-hydrogen",
}
DEFAULT_MODEL = "neon"
EFFORTS = ("low", "medium", "high")
DEFAULT_EFFORT = "medium"
AGENT_NAME = "prompt-only"
SYSTEM_PROMPT = "You are a helpful assistant."
MAX_OUTPUT_TOKENS = {
    "gemini-4-neon": 65536,
    "gemini-4-carbon": 65536,
    "gemini-helium": 65535,
    "gemini-4-hydrogen": 65536,
}
TIMEOUT_S = 3600
INSPECT_TIMEOUT_S = 120
FAKE_KEY = "dry-run-fake-key"
DEAD_PROXY = "http://127.0.0.1:9"
CUT_OFF_MARKERS = ("exceeded the output token limit", "output token limit", "max_tokens")
REMOVED_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "AGY_LLM_GATEWAY_URL",
    "AGY_LLM_GATEWAY_API_KEY",
    "AGY_LLM_GATEWAY_WIRE_PROTOCOL",
    "AGY_LLM_GATEWAY_CA_CERT",
    "AI_AGENT",
)
REMOVED_PREFIXES = ("CLAUDE", "ANTHROPIC_", "OPENAI_", "CODEX_", "DEEPSEEK_")
LIMITS = [
    "The dry run uses the same HOME as a live run, with AGY_LLM_GATEWAY_URL and a fake API key against a local "
    "Gemini API stand-in. A live run uses the saved Antigravity login, which may differ in account metadata or "
    "server-side processing.",
    "Antigravity wraps the system prompt in <System Prompt>...</System Prompt> and the user prompt in "
    "<USER_REQUEST>...</USER_REQUEST>. The reader unwraps these tags to verify verbatim inclusion, while "
    "recording appended metadata blocks as added text.",
    "The dry run and the real request are separate sessions: timestamps and session IDs differ.",
]


def environment(parent: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Keep the saved Antigravity login, dropping parent session state and API/gateway overrides."""
    source = os.environ if parent is None else parent
    return {k: v for k, v in source.items()
            if k not in REMOVED_VARS and not k.startswith(REMOVED_PREFIXES)}


def dry_run_environment(base_url: str) -> Dict[str, str]:
    """The live environment, with the same home, but a local gateway stand-in, a fake key and no route outside loopback."""
    proxies = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
    return {
        **{k: v for k, v in environment().items() if k.upper() not in proxies},
        "AGY_LLM_GATEWAY_URL": base_url,
        "AGY_LLM_GATEWAY_API_KEY": FAKE_KEY,
        "HTTP_PROXY": DEAD_PROXY,
        "HTTPS_PROXY": DEAD_PROXY,
        "ALL_PROXY": DEAD_PROXY,
        "http_proxy": DEAD_PROXY,
        "https_proxy": DEAD_PROXY,
        "all_proxy": DEAD_PROXY,
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }


def write_prompt_only_agent(workdir: Path) -> Path:
    agent_dir = workdir / ".agents" / "agents"
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_file = agent_dir / (AGENT_NAME + ".md")
    agent_file.write_text(
        "---\n"
        f"name: {AGENT_NAME}\n"
        "description: Prompt-only agent with no tools\n"
        "mainAgent: true\n"
        "excludeDefaultComponents: true\n"
        "tools: []\n"
        "skills: []\n"
        "---\n"
        f"{SYSTEM_PROMPT}\n",
        encoding="utf-8",
    )
    return agent_file


def command(prompt: str, model_id: str, effort: str, agy: str = "agy") -> List[str]:
    return [
        agy,
        "--no-server",
        "--disable-slash-commands",
        "--agent",
        AGENT_NAME,
        "--model",
        model_id,
        "--effort",
        effort,
        "--output-format",
        "json",
        "--print=" + prompt,
    ]


def load_transcript_thinking(conversation_id: Optional[str], home: Optional[Path] = None) -> Optional[str]:
    """Read thought summaries saved by agy for a conversation_id, if present on disk."""
    if not conversation_id:
        return None
    base = home or Path.home()
    path = base / ".gemini" / "antigravity-cli" / "brain" / conversation_id / ".system_generated" / "logs" / "transcript_full.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    parts: List[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        thinking = entry.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            parts.append(thinking.strip())
    return "\n\n".join(parts) if parts else None


def parse_output(stdout: str, elapsed_s: float, stderr: str = "", returncode: int = 0) -> Reply:
    """The reply and its usage, from `agy --output-format json`. Raises RuntimeError on failure."""
    try:
        data = json.loads(stdout)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError as e:
        detail = (stderr or stdout).strip()[:500]
        raise RuntimeError("agy returned malformed JSON: " + detail) from e

    status = str(data.get("status", ""))
    error = str(data.get("error") or stderr.strip() or "")
    u = data.get("usage")
    if u is not None and not isinstance(u, dict):
        raise RuntimeError("agy returned malformed usage")
    usage_dict = u or {}
    tokens = Tokens(
        input=usage_dict.get("input_tokens"),
        cache_read=usage_dict.get("cache_read_tokens"),
        cache_write=None,
        output=usage_dict.get("output_tokens"),
        reasoning=usage_dict.get("thinking_tokens"),
        raw=usage_dict or None,
    )
    duration_seconds = data.get("duration_seconds")
    harness_ms = round(duration_seconds * 1000) if isinstance(duration_seconds, (int, float)) else None
    usage = Usage(tokens, Cost(None), Time(round(elapsed_s, 3), harness_ms))

    if returncode or status != "SUCCESS":
        lowered = error.lower()
        if any(marker in lowered for marker in CUT_OFF_MARKERS):
            return Reply(text="", status="cut_off", usage=usage, models=[], raw=data)
        raise RuntimeError("agy failed: " + (error or "unknown error")[:500])

    response = data.get("response")
    if not isinstance(response, str):
        raise RuntimeError("agy returned no response text")
    return Reply(text=response.rstrip("\n"), status="ok", usage=usage, models=[], raw=data)


class AgyAdapter:
    name = NAME
    adapter_version = ADAPTER_VERSION

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT, agy: str = "agy",
                 timeout: int = TIMEOUT_S, inspect_timeout: int = INSPECT_TIMEOUT_S,
                 allow_tools: Sequence[str] = ()) -> None:
        if model not in MODEL_IDS:
            raise ValueError("unknown model %r; known: %s" % (model, ", ".join(MODEL_IDS)))
        if effort not in EFFORTS:
            raise ValueError("unknown effort %r; known: %s" % (effort, ", ".join(EFFORTS)))
        self.model, self.model_id, self.effort = model, MODEL_IDS[model], effort
        self.agy, self.timeout, self.inspect_timeout = agy, timeout, inspect_timeout
        self.allow_tools = tuple(allow_tools)

    def settings(self) -> Dict[str, Any]:
        return {
            "system_prompt": SYSTEM_PROMPT,
            "command": command("<prompt>", self.model_id, self.effort, self.agy),
            "agent": AGENT_NAME,
            "max_output_tokens": MAX_OUTPUT_TOKENS[self.model_id],
            "allowed_tools": list(self.allow_tools),
            "timeout_s": self.timeout,
            "inspect_timeout_s": self.inspect_timeout,
            "workdir": "fresh empty temporary directory with .agents/agents/prompt-only.md",
            "authentication": "saved Antigravity login",
            "environment_removed": [prefix + "*" for prefix in REMOVED_PREFIXES] + list(REMOVED_VARS),
        }

    def intent(self, prompt: str) -> Intent:
        return Intent(prompt, self.model_id, self.effort, MAX_OUTPUT_TOKENS[self.model_id], SYSTEM_PROMPT,
                      allowed_tools=self.allow_tools)

    def version(self) -> str:
        try:
            done = subprocess.run([self.agy, "--version"], env=environment(), capture_output=True,
                                  text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.strip() if not done.returncode else ""

    def _run(self, prompt: str, timeout: int, base_url: Optional[str] = None) -> Reply:
        clock = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="work-") as folder:
                root = Path(folder)
                work = root / "work"
                work.mkdir()
                write_prompt_only_agent(work)
                env = dry_run_environment(base_url) if base_url is not None else environment()
                done = subprocess.run(
                    command(prompt, self.model_id, self.effort, self.agy),
                    cwd=work, env=env, capture_output=True, encoding="utf-8", timeout=timeout,
                )
        except OSError as e:
            raise RuntimeError("could not run agy: %s" % e) from e
        reply = parse_output(done.stdout, time.monotonic() - clock, done.stderr, done.returncode)
        if base_url is None and reply.status == "ok":
            cid = reply.raw.get("conversation_id") if isinstance(reply.raw, dict) else None
            thinking = load_transcript_thinking(cid if isinstance(cid, str) else None)
            if thinking:
                reply.reasoning = thinking
                reply.raw["thinking"] = thinking
        return reply

    def inspect(self, prompt: str) -> Inspection:
        clock = time.monotonic()
        intent = self.intent(prompt)
        error = None
        requests: List[Dict[str, Any]] = []
        sent = []
        try:
            with CaptureServer() as server:
                requests = server.requests
                try:
                    reply = self._run(prompt, self.inspect_timeout, server.url)
                    if reply.text != REPLY_TEXT:
                        error = "agy did not return the local stand-in's reply"
                finally:
                    sent = [read_gemini_request(r["path"], r["body"]) for r in server.model_requests]
        except subprocess.TimeoutExpired:
            error = "no answer within %d s" % self.inspect_timeout
        except OSError as e:
            error = "local Gemini server failed: %s" % e
        except RuntimeError as e:
            error = str(e).replace(FAKE_KEY, "<redacted>")
        except (AttributeError, TypeError, ValueError):
            error = "agy returned a malformed request or reply"

        for request in requests:
            request["headers"] = {k: v for k, v in request["headers"].items() if k.lower() == "content-type"}
            body = request["body"]
            if isinstance(body, dict) and isinstance(body.get("labels"), dict):
                for key in ("cascade_id", "root_cascade_id", "trajectory_id", "request_id"):
                    body["labels"].pop(key, None)
        limits = list(LIMITS)
        if self.allow_tools:
            limits.append(
                "Opt-in tool allowance enabled for: %s. Antigravity injects these built-in tool declaration(s) "
                "even when the agent specifies excludeDefaultComponents: true and tools: []."
                % ", ".join(self.allow_tools)
            )
        return Inspection(checks=intent.check(sent), added=intent.added(sent), requests=requests,
                          limits=limits, elapsed_s=round(time.monotonic() - clock, 3), error=error)

    def ask(self, prompt: str) -> Reply:
        return self._run(prompt, self.timeout)
