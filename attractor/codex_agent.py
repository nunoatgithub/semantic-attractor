"""One text-only GPT turn through Codex CLI, inspected against a local Responses API before use."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapter import Cost, Inspection, Intent, Reply, Time, Tokens, Usage
from .capture import CaptureServer, REPLY_TEXT, read_responses_request

NAME = "codex"
ADAPTER_VERSION = "1"
DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_EFFORT = "medium"
EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
SYSTEM_PROMPT = "You are a helpful assistant."
TIMEOUT_S = 3600
INSPECT_TIMEOUT_S = 120
FAKE_KEY = "dry-run-fake-key"
DEAD_PROXY = "http://127.0.0.1:9"
REMOVED_PREFIXES = ("CODEX_", "OPENAI_", "CLAUDE", "ANTHROPIC_", "DEEPSEEK_")
REMOVED_VARS = ("AI_AGENT", "RUST_LOG")
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
LIMITS = [
    "The dry run uses the same Codex home as a live run, with a fake API key and a local stand-in for the API. "
    "Global instructions (AGENTS.md) in that home block the call.",
    "The capture shows what Codex sent in a separate session. It cannot show provider-side changes or the "
    "effective output limit. Codex leaves max_output_tokens to the provider.",
]


def environment() -> Dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if k == "CODEX_HOME" or (not k.startswith(REMOVED_PREFIXES) and k not in REMOVED_VARS)}


def global_instructions(env: Dict[str, str]) -> List[Path]:
    """Instruction files that Codex adds to every call. No option turns them off."""
    home = Path(env.get("CODEX_HOME") or Path(env.get("HOME") or Path.home()) / ".codex")
    return [home / name for name in ("AGENTS.md", "AGENTS.override.md") if (home / name).exists()]


def dry_run_environment() -> Dict[str, str]:
    """The live environment, with the same home, but a fake key and no route outside loopback."""
    env = {k: v for k, v in environment().items() if k.upper() not in PROXY_VARS}
    return {**env, "CODEX_API_KEY": FAKE_KEY, "HTTP_PROXY": DEAD_PROXY, "HTTPS_PROXY": DEAD_PROXY,
            "ALL_PROXY": DEAD_PROXY, "NO_PROXY": "127.0.0.1"}


def write_catalog(path: Path, model_id: str, effort: str, codex: str, env: Dict[str, str], timeout: int) -> None:
    done = subprocess.run([codex, "debug", "models", "--bundled"], cwd=path.parent, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError("codex debug models --bundled failed: " + done.stderr.strip()[-500:])
    try:
        models = json.loads(done.stdout)["models"]
        model = next((m for m in models if m["slug"] == model_id), None)
        if model is None:
            raise RuntimeError("model %r is missing from codex debug models --bundled" % model_id)
        levels = [level["effort"] for level in model.get("supported_reasoning_levels", [])]
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeError("invalid Codex model catalog") from e
    if levels and effort not in levels:
        raise RuntimeError("%s supports these efforts: %s" % (model_id, ", ".join(levels)))

    model.update(base_instructions=SYSTEM_PROMPT, use_responses_lite=False, tool_mode="direct",
                 multi_agent_version="disabled", experimental_supported_tools=[],
                 supports_search_tool=False, node_repl_disabled=True)
    model.pop("apply_patch_tool_type", None)
    if model.get("model_messages"):
        model["model_messages"]["instructions_template"] = SYSTEM_PROMPT
    path.write_text(json.dumps({"models": [model]}), encoding="utf-8")


def command(model_id: str, effort: str, codex: str = "codex", base_url: Optional[str] = None) -> List[str]:
    args = [codex, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--strict-config", "--json",
            "--model", model_id, "--sandbox", "read-only", "--reasoning-summary", "detailed",
            "-c", 'approval_policy="never"',
            "-c", 'model_provider="attractor"',
            "-c", 'model_providers.attractor={name="Attractor",wire_api="responses",'
                  'requires_openai_auth=true,request_max_retries=0,stream_max_retries=0}',
            "-c", "model_reasoning_effort=" + json.dumps(effort),
            "-c", 'model_catalog_json="../model.json"', "-c", "project_doc_max_bytes=0",
            "-c", "include_environment_context=false", "-c", "include_permissions_instructions=false",
            "-c", "include_collaboration_mode_instructions=false", "-c", "include_apps_instructions=false",
            "-c", "skills.bundled.enabled=false", "-c", "skills.include_instructions=false",
            "-c", "tools.experimental_request_user_input.enabled=false", "-c", 'web_search="disabled"',
            "-c", "suppress_unstable_features_warning=true", "--enable", "skip_host_skill_discovery"]
    for feature in ("apps", "plugins", "memories", "hooks", "shell_tool", "view_image", "image_generation",
                    "sleep_tool", "goals", "multi_agent", "multi_agent_v2", "enable_request_compression",
                    "unbounded_connection_retries"):
        args += ["--disable", feature]
    if base_url is not None:
        args += ["-c", "model_providers.attractor.base_url=" + json.dumps(base_url + "/v1"),
                 "-c", 'cli_auth_credentials_store="file"']
    return args + ["-"]


def parse_output(stdout: str, elapsed_s: float, stderr: str = "", returncode: int = 0) -> Reply:
    try:
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        if any(not isinstance(e, dict) for e in events):
            raise ValueError
    except ValueError as e:
        raise RuntimeError("codex returned malformed JSONL") from e
    completed = None
    message = None
    failed = None
    reasoning_parts: List[str] = []
    for event in events:
        kind = event.get("type")
        if kind == "turn.completed":
            completed = event
        elif kind == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                message = item.get("text")
            elif isinstance(item, dict) and item.get("type") == "reasoning":
                if isinstance(item.get("text"), str) and item["text"].strip():
                    reasoning_parts.append(item["text"].strip())
                summary = item.get("summary")
                if isinstance(summary, list):
                    for part in summary:
                        if isinstance(part, str) and part.strip():
                            reasoning_parts.append(part.strip())
                        elif isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                            reasoning_parts.append(part["text"].strip())
        elif kind == "turn.failed":
            detail = event.get("error")
            failed = detail.get("message") if isinstance(detail, dict) else detail
            failed = str(failed or "turn failed")
        elif kind == "error":
            failed = str(event.get("message") or "unknown error")

    error = failed or stderr.strip() or "missing completed turn or final agent message"
    cut_off = False
    if returncode or failed or completed is None or not isinstance(message, str):
        if not any(reason in error.lower() for reason in ("max_output_tokens", "output token limit")):
            raise RuntimeError("codex failed: " + error[:500])
        cut_off = True

    turn = completed or {}
    u = turn.get("usage") or {}
    if not isinstance(u, dict):
        raise RuntimeError("codex returned malformed usage")
    total, cached, written = u.get("input_tokens"), u.get("cached_input_tokens"), u.get("cache_write_tokens")
    if any(n is not None and not isinstance(n, int) for n in (total, cached, written)):
        raise RuntimeError("codex returned malformed token counts")
    uncached = total - (cached or 0) - (written or 0) if total is not None else None
    tokens = Tokens(input=uncached, cache_read=cached, cache_write=written,
                    output=u.get("output_tokens"), reasoning=u.get("reasoning_output_tokens"), raw=u or None)
    usage = Usage(tokens, Cost(None), Time(round(elapsed_s, 3), turn.get("duration_ms")))
    models = sorted({e["model"] for e in events if isinstance(e.get("model"), str)})
    reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None
    return Reply(text="" if cut_off else message, status="cut_off" if cut_off else "ok",
                 usage=usage, models=models, raw={"events": events}, reasoning=reasoning)


class CodexAdapter:
    name = NAME
    adapter_version = ADAPTER_VERSION

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT, codex: str = "codex",
                 timeout: int = TIMEOUT_S, inspect_timeout: int = INSPECT_TIMEOUT_S) -> None:
        if not re.fullmatch(r"gpt-[a-z0-9][a-z0-9.-]*", model):
            raise ValueError("expected a GPT model ID from codex debug models --bundled")
        if effort not in EFFORTS:
            raise ValueError("unknown effort %r; known: %s" % (effort, ", ".join(EFFORTS)))
        self.model = self.model_id = model
        self.effort, self.codex = effort, codex
        self.timeout, self.inspect_timeout = timeout, inspect_timeout

    def settings(self) -> Dict[str, Any]:
        return {"system_prompt": SYSTEM_PROMPT, "command": command(self.model_id, self.effort, self.codex),
                "max_output_tokens": None, "timeout_s": self.timeout, "workdir": "fresh empty temporary directory",
                "model_catalog": "codex debug models --bundled with coding instructions and tools replaced",
                "authentication": "saved Codex login", "inspect_timeout_s": self.inspect_timeout,
                "environment_removed": [prefix + "*" for prefix in REMOVED_PREFIXES] + list(REMOVED_VARS),
                "environment_kept": ["CODEX_HOME"]}

    def version(self) -> str:
        try:
            done = subprocess.run([self.codex, "--version"], env=environment(), capture_output=True,
                                  text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.strip() if not done.returncode else ""

    def _run(self, prompt: str, timeout: int, base_url: Optional[str] = None) -> Reply:
        clock = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="attractor-codex-") as folder:
                root = Path(folder)
                work = root / "work"
                work.mkdir()
                env = dry_run_environment() if base_url is not None else environment()
                write_catalog(root / "model.json", self.model_id, self.effort, self.codex, env, timeout)
                done = subprocess.run(command(self.model_id, self.effort, self.codex, base_url), cwd=work, env=env,
                                      input=prompt, capture_output=True, encoding="utf-8", timeout=timeout)
        except OSError as e:
            raise RuntimeError("could not run codex: %s" % e) from e
        return parse_output(done.stdout, time.monotonic() - clock, done.stderr, done.returncode)

    def inspect(self, prompt: str) -> Inspection:
        clock = time.monotonic()
        intent = Intent(prompt, self.model_id, self.effort, None, SYSTEM_PROMPT)
        error = None
        requests = []
        sent = []
        try:
            with CaptureServer() as server:
                requests = server.requests
                try:
                    reply = self._run(prompt, self.inspect_timeout, server.url)
                    if reply.text != REPLY_TEXT:
                        error = "codex did not return the local stand-in's reply"
                finally:
                    sent = [read_responses_request(r["body"]) for r in server.model_requests]
        except subprocess.TimeoutExpired:
            error = "no answer within %d s" % self.inspect_timeout
        except OSError as e:
            error = "local Responses server failed: %s" % e
        except RuntimeError as e:
            error = str(e).replace(FAKE_KEY, "<redacted>")
        except (AttributeError, TypeError, ValueError):
            error = "codex returned a malformed request or reply"

        for request in requests:
            request["headers"] = {k: v for k, v in request["headers"].items() if k.lower() == "content-type"}
            body = request["body"]
            if isinstance(body, dict):
                body.pop("client_metadata", None)
                body.pop("prompt_cache_key", None)
                if isinstance(body.get("input"), list):
                    for item in body["input"]:
                        if isinstance(item, dict):
                            item.pop("id", None)
        checks = intent.check(sent)
        checks["no AGENTS.md in the Codex home"] = not global_instructions(environment())
        return Inspection(checks=checks, added=intent.added(sent), requests=requests,
                          limits=list(LIMITS), elapsed_s=round(time.monotonic() - clock, 3), error=error)

    def ask(self, prompt: str) -> Reply:
        return self._run(prompt, self.timeout)
