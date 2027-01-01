"""The DeepSeek adapter: DeepSeek models through DeepSeek's Anthropic-compatible Messages API."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from .adapter import Cost, Inspection, Intent, Reply, Time, Tokens, Usage
from .capture import CaptureServer, read_request

NAME = "deepseek"
ADAPTER_VERSION = "1"
MODELS = ("deepseek-flash", "deepseek-v4-pro")
DEFAULT_MODEL = "deepseek-flash"
EFFORTS = ("low", "high", "max")
DEFAULT_EFFORT = "low"
DEFAULT_BASE_URL = "https://api.deepseek.com/anthropic"
SYSTEM_PROMPT = "You are a helpful assistant."
MAX_OUTPUT_TOKENS = 128000
TIMEOUT_S = 1800
FAKE_KEY = "dry-run-fake-key"

PRICES = {"deepseek-flash": {"off": {"hit": 0.003, "miss": 0.15, "out": 0.60},
                             "peak": {"hit": 0.006, "miss": 0.30, "out": 1.20}},
          "deepseek-v4-pro": {"off": {"hit": 0.022, "miss": 0.66, "out": 1.98},
                              "peak": {"hit": 0.044, "miss": 1.32, "out": 3.96}}}
PRICES_SOURCE = "DeepSeek's published prices as recorded in November 2026"
LIMITS = [
    "There is no harness: the dry run sends the very request the adapter builds, so nothing is added to the "
    "prompt. It cannot show how DeepSeek's servers treat that request, for example how they apply the effort.",
]


def is_peak(at: datetime) -> bool:
    return at.weekday() < 5 and (1 <= at.hour < 4 or 6 <= at.hour < 10)


def estimate_cost(model_id: str, input_tokens: int, cache_read: int, output_tokens: int, at: datetime) -> Cost:
    period = "peak" if is_peak(at) else "off"
    price = PRICES[model_id][period]
    amount = (input_tokens * price["miss"] + cache_read * price["hit"] + output_tokens * price["out"]) / 1_000_000
    return Cost(round(amount, 6), "USD", "estimated from %s, %s-peak rates: input %s, cache read %s, output %s per "
                                         "million tokens" % (PRICES_SOURCE, period, price["miss"], price["hit"],
                                                             price["out"]))


def body(prompt: str, model_id: str, effort: str) -> Dict[str, Any]:
    return {"model": model_id, "max_tokens": MAX_OUTPUT_TOKENS, "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "enabled"}, "output_config": {"effort": effort}}


def post(url: str, key: str, payload: Dict[str, Any], timeout: int, direct: bool = False) -> Dict[str, Any]:
    request = urllib.request.Request(url.rstrip("/") + "/v1/messages", data=json.dumps(payload).encode("utf-8"),
                                     method="POST", headers={"Content-Type": "application/json",
                                                             "anthropic-version": "2023-06-01",
                                                             "Authorization": "Bearer " + key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError("DeepSeek API failed: HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:500]))
    except urllib.error.URLError as e:
        raise RuntimeError("DeepSeek API unreachable: %s" % e.reason)


def parse_reply(data: Dict[str, Any], model_id: str, elapsed_s: float, at: datetime) -> Reply:
    stop = data.get("stop_reason")
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    thinking_parts = [b.get("thinking", "").strip() for b in data.get("content", [])
                      if b.get("type") == "thinking" and isinstance(b.get("thinking"), str) and b.get("thinking").strip()]
    reasoning = "\n\n".join(thinking_parts) if thinking_parts else None
    u = data.get("usage") or {}
    cache_write = u.get("cache_creation_input_tokens")
    cache_read = u.get("cache_read_input_tokens")
    tokens = Tokens(input=u.get("input_tokens"), cache_read=cache_read, cache_write=cache_write,
                    output=u.get("output_tokens"), reasoning=(u.get("output_tokens_details") or {}).get("thinking_tokens"),
                    raw=u or None)
    if tokens.input is None or tokens.output is None:
        cost = Cost(None)
    else:
        cost = estimate_cost(model_id, tokens.input + (cache_write or 0), cache_read or 0, tokens.output, at)
    return Reply(text="" if stop == "max_tokens" else text, status="cut_off" if stop == "max_tokens" else "ok",
                 usage=Usage(tokens, cost, Time(round(elapsed_s, 3))),
                 models=[data["model"]] if data.get("model") else [], raw=data, reasoning=reasoning)


class DeepSeekAdapter:
    name = NAME
    adapter_version = ADAPTER_VERSION

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT, timeout: int = TIMEOUT_S) -> None:
        if model not in MODELS:
            raise ValueError("unknown model %r; known: %s" % (model, ", ".join(MODELS)))
        if effort not in EFFORTS:
            raise ValueError("unknown effort %r; known: %s" % (effort, ", ".join(EFFORTS)))
        self.model = self.model_id = model
        self.effort, self.timeout = effort, timeout

    @staticmethod
    def base_url() -> str:
        return (os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")

    def settings(self) -> Dict[str, Any]:
        return {"system_prompt": SYSTEM_PROMPT, "endpoint": self.base_url() + "/v1/messages",
                "max_output_tokens": MAX_OUTPUT_TOKENS, "timeout_s": self.timeout, "thinking": "enabled",
                "prices": PRICES[self.model_id], "prices_source": PRICES_SOURCE}

    def version(self) -> str:
        return "DeepSeek Anthropic-compatible API at %s (no harness)" % self.base_url()

    def inspect(self, prompt: str) -> Inspection:
        clock = time.monotonic()
        intent = Intent(prompt, self.model_id, self.effort, MAX_OUTPUT_TOKENS, SYSTEM_PROMPT)
        with CaptureServer() as server:
            error = None
            try:
                post(server.url, FAKE_KEY, body(prompt, self.model_id, self.effort), 60, direct=True)
            except RuntimeError as e:
                error = str(e)
            sent = [read_request(r["body"]) for r in server.model_requests]
            return Inspection(checks=intent.check(sent), added=intent.added(sent), requests=server.requests,
                              limits=list(LIMITS), elapsed_s=round(time.monotonic() - clock, 3), error=error)

    def ask(self, prompt: str) -> Reply:
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("no DeepSeek API key: set DEEPSEEK_API_KEY")
        at, clock = datetime.now(timezone.utc), time.monotonic()
        data = post(self.base_url(), key, body(prompt, self.model_id, self.effort), self.timeout)
        return parse_reply(data, self.model_id, time.monotonic() - clock, at)
