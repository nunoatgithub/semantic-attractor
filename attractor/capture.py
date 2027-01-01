"""A local stand-in for the model APIs the adapters' dry runs talk to. No model is called.

It speaks three APIs, one per path:

- Anthropic Messages API, POST /v1/messages (Claude Code, the DeepSeek adapter): a streamed or plain message;
- OpenAI Responses API, POST /v1/responses (Codex CLI): a streamed response;
- Google Gemini API, GET /v1beta/models and POST /v1beta/models/<model>:streamGenerateContent (Antigravity CLI):
  a model list and a streamed response.

Each answer is a short reply ("DRY RUN"), so the client finishes normally after one request. Every other path,
and every other GET, gets a 404; HEAD gets an empty 200. Every request is recorded, without the credential
headers (authorization, x-api-key, x-goog-api-key, cookie).
"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence

from .adapter import Sent

REPLY_TEXT = "DRY RUN"
SECRET_HEADERS = {"authorization", "x-api-key", "x-goog-api-key", "cookie"}
MODEL_PATHS = ("/v1/messages", "/v1/responses")
GEMINI_GENERATE = re.compile(r"^/v1beta/models/([^/:]+):(streamGenerateContent|generateContent)$")
GEMINI_MODELS = ("gemini-4-neon", "gemini-4-carbon", "gemini-helium", "gemini-4-hydrogen")


def _events(model: str) -> bytes:
    events = [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_dry_run", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": REPLY_TEXT}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 2}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join("event: %s\ndata: %s\n\n" % (name, json.dumps(data)) for name, data in events).encode()


def _response_events() -> bytes:
    events = [
        {"type": "response.created", "response": {"id": "resp_dry_run"}},
        {"type": "response.output_item.done", "item": {
            "id": "msg_dry_run", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": REPLY_TEXT, "annotations": []}]}},
        {"type": "response.completed", "response": {"id": "resp_dry_run", "status": "completed",
            "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}},
    ]
    return "".join("data: %s\n\n" % json.dumps(event) for event in events).encode()


def _gemini_models_payload(models: Sequence[str]) -> bytes:
    entries = [{"name": "models/" + m, "displayName": m,
                "supportedGenerationMethods": ["generateContent", "streamGenerateContent"]}
               for m in models]
    return json.dumps({"models": entries}).encode()


def _gemini_events() -> bytes:
    chunk = {"candidates": [{"content": {"role": "model", "parts": [{"text": REPLY_TEXT}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3}}
    return ("data: %s\n\n" % json.dumps(chunk)).encode()


def _is_model_path(path: str) -> bool:
    clean = path.split("?")[0]
    return clean in MODEL_PATHS or bool(GEMINI_GENERATE.match(clean))


class CaptureServer:
    """Use as a context manager; `url` is the base URL to give the client, `requests` what it sent."""

    def __init__(self, gemini_models: Sequence[str] = GEMINI_MODELS) -> None:
        self.requests: List[Dict[str, Any]] = []
        captured = self.requests
        models_payload = _gemini_models_payload(gemini_models)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _record(self, body: Any) -> None:
                captured.append({"method": self.command, "path": self.path, "body": body,
                                 "headers": {k: v for k, v in self.headers.items()
                                             if k.lower() not in SECRET_HEADERS}})

            def _send(self, status: int, payload: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length", 0) or 0))
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = raw.decode(errors="replace")
                self._record(body)
                path = self.path.split("?")[0]
                if path == "/v1/responses" and isinstance(body, dict):
                    self._send(200, _response_events(), "text/event-stream")
                elif GEMINI_GENERATE.match(path) and isinstance(body, dict):
                    if path.endswith(":streamGenerateContent"):
                        self._send(200, _gemini_events(), "text/event-stream")
                    else:
                        reply = {"candidates": [{"content": {"role": "model", "parts": [{"text": REPLY_TEXT}]},
                                                 "finishReason": "STOP"}],
                                 "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2,
                                                   "totalTokenCount": 3}}
                        self._send(200, json.dumps(reply).encode(), "application/json")
                elif path == "/v1/messages" and isinstance(body, dict):
                    if body.get("stream"):
                        self._send(200, _events(body.get("model", "")), "text/event-stream")
                    else:
                        message = {"id": "msg_dry_run", "type": "message", "role": "assistant",
                                   "model": body.get("model", ""), "content": [{"type": "text", "text": REPLY_TEXT}],
                                   "stop_reason": "end_turn", "stop_sequence": None,
                                   "usage": {"input_tokens": 1, "output_tokens": 2}}
                        self._send(200, json.dumps(message).encode(), "application/json")
                else:
                    self._send(404, b"{}", "application/json")

            def do_GET(self) -> None:
                self._record(None)
                if self.path.split("?")[0] == "/v1beta/models":
                    self._send(200, models_payload, "application/json")
                else:
                    self._send(404, b"{}", "application/json")

            def do_HEAD(self) -> None:
                self._record(None)
                self.send_response(200)
                self.send_header("content-length", "0")
                self.end_headers()

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "CaptureServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    @property
    def model_requests(self) -> List[Dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST" and _is_model_path(r["path"])]


# ---- reading API requests in the contract's terms --------------------------------------------------------

def _texts(content: Any) -> List[str]:
    if isinstance(content, str):
        return [content]
    return [part.get("text", json.dumps(part)) for part in content or []]


def read_request(body: Any) -> Sent:
    """A Messages API request body, in the contract's terms."""
    body = body if isinstance(body, dict) else {}
    return Sent(model=body.get("model"), effort=(body.get("output_config") or {}).get("effort"),
                output_limit=body.get("max_tokens"), tools=len(body.get("tools") or []),
                system=_texts(body.get("system")),
                messages=[{"role": m.get("role", "?"), "text": t} for m in body.get("messages", [])
                          for t in _texts(m.get("content"))])


def read_responses_request(body: Any) -> Sent:
    """Codex can send instructions at the top level or as developer messages in the input."""
    body = body if isinstance(body, dict) else {}
    system = _texts(body.get("instructions") or [])
    messages = []
    items = body.get("input") or []
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        role = item.get("role", "?")
        texts = _texts(item.get("content"))
        if role in ("system", "developer"):
            system.extend(texts)
        else:
            messages.extend({"role": role, "text": t} for t in texts)
    return Sent(model=body.get("model"), effort=(body.get("reasoning") or {}).get("effort"),
                output_limit=body.get("max_output_tokens"), tools=len(body.get("tools") or []),
                system=system, messages=messages)


def _split_tagged(text: str, tag: str) -> Optional[List[str]]:
    """Split a text containing <tag>\\n...\\n</tag> into [before, inner, after], omitting empty outer parts."""
    open_tag, close_tag = "<%s>\n" % tag, "\n</%s>" % tag
    start = text.find(open_tag)
    if start == -1:
        return None
    inner_start = start + len(open_tag)
    end = text.find(close_tag, inner_start)
    if end == -1:
        return None
    before = text[:start].strip("\n")
    inner = text[inner_start:end]
    after = text[end + len(close_tag):].strip("\n")
    parts = []
    if before:
        parts.append(before)
    parts.append(inner)
    if after:
        parts.append(after)
    return parts


def _gemini_tools(tools: Any) -> tuple:
    if not isinstance(tools, list):
        return 0, []
    total = 0
    names: List[str] = []
    for entry in tools:
        if not isinstance(entry, dict):
            total += 1
            continue
        decls = entry.get("functionDeclarations")
        if isinstance(decls, list):
            total += len(decls)
            for decl in decls:
                if isinstance(decl, dict) and isinstance(decl.get("name"), str):
                    names.append(decl["name"])
        for k in entry:
            if k != "functionDeclarations":
                total += 1
                names.append(k)
    return total, names


def read_gemini_request(path: str, body: Any) -> Sent:
    """A Gemini generateContent/streamGenerateContent request, in the contract's terms."""
    body = body if isinstance(body, dict) else {}
    match = GEMINI_GENERATE.match(path.split("?")[0])
    model = match.group(1) if match else body.get("model")
    gen = body.get("generationConfig") or {}
    thinking = gen.get("thinkingConfig") or {}
    level = thinking.get("thinkingLevel")
    effort = level.lower() if isinstance(level, str) else None

    system: List[str] = []
    sys_inst = body.get("systemInstruction") or {}
    for text in _texts(sys_inst.get("parts")):
        split = _split_tagged(text, "System Prompt")
        system.extend(split if split is not None else [text])

    messages: List[Dict[str, str]] = []
    for item in body.get("contents") or []:
        role = item.get("role", "?")
        for text in _texts(item.get("parts")):
            split = _split_tagged(text, "USER_REQUEST") if role == "user" else None
            for part in (split if split is not None else [text]):
                messages.append({"role": role, "text": part})

    tool_count, tool_names = _gemini_tools(body.get("tools"))
    return Sent(model=model, effort=effort, output_limit=gen.get("maxOutputTokens"),
                tools=tool_count, system=system, messages=messages, tool_names=tool_names)
