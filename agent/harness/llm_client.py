"""Tool-calling client for any OpenAI-compatible chat API (Ollama, the team PC gateway, hosted APIs).

Two ways to let a model call tools:

* native   - the model gets the tools in the API's `tools` field and replies with `tool_calls`.
             Works for models trained for it (Qwen, Llama 3.1, Mistral ...).
* prompted - the tools are described in the system prompt and the model must reply with one JSON
             object: {"tool": name, "arguments": {...}} or {"final": "answer"}. Works with any model,
             including Gemma 3, which Ollama serves without native tool support.

mode="auto" tries native first and switches to prompted (and remembers it) if the server says the
model does not support tools. Every reply reports which mode produced it, for the evaluation.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "gemma3:4b"
EXTRA_HEADERS = {"ngrok-skip-browser-warning": "1"}
# Qwen3 thinks at length before every reply; "/no_think" in the system prompt shortens it (measured on the
# team PC's GTX 1660: ~5-12 s per call instead of 20-50 s). Ollama's OpenAI endpoint has no off switch.
MODEL_SYSTEM_SUFFIX = {"qwen3:": " /no_think"}
# Qwen3.5 ignores "/no_think" but newer Ollama versions turn its thinking off with this request field.
MODEL_EXTRA_PAYLOAD = {"qwen3.5": {"reasoning_effort": "none"}}
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
# Upper limit on one reply. Small models sometimes repeat a fragment until they hit the limit (seen: Gemma 3
# writing ”}”}”}... for 25 s); the longest real answers in the evaluation are well under this.
MAX_TOKENS = 1024
# Ollama stops a reply that keeps repeating itself and returns HTTP 500. That is one bad reply, not a server
# outage: the harness treats it like an unreadable reply and asks again.
REPEAT_ABORT = re.compile(r"repeat limit|repetition", re.I)
NO_TOOL_SUPPORT = re.compile(r"does not support tools|tools? (are|is) not supported|tool.?call.*not supported", re.I)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])
    raw_arguments: str | None = None   # what the model sent, if it was not valid JSON


@dataclass
class AssistantTurn:
    content: str                        # final text (empty when the model called tools)
    tool_calls: list[ToolCall]
    mode: str                           # "native" or "prompted"
    raw: str                            # the model's raw output, for the trace
    latency_s: float
    format_error: str | None = None     # the reply could not be read as a tool call or answer
    usage: dict = field(default_factory=dict)


class ToolLLM:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 mode: str = "auto", temperature: float = 0.1, timeout: float = 180.0,
                 transport: httpx.BaseTransport | None = None):
        env = os.environ.get
        self.base_url = (base_url or env("SARP_LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or env("SARP_LLM_MODEL") or DEFAULT_MODEL
        self.api_key = api_key if api_key is not None else env("SARP_LLM_API_KEY", "")
        if mode not in ("auto", "native", "prompted"):
            raise ValueError("mode must be auto, native or prompted")
        self.mode = mode
        self.temperature = temperature
        self.timeout = timeout
        self.transport = transport

    # ------------------------------------------------------------------ HTTP
    def _post(self, payload: dict) -> dict:
        payload |= next((x for prefix, x in MODEL_EXTRA_PAYLOAD.items() if self.model.startswith(prefix)), {})
        headers = dict(EXTRA_HEADERS)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(transport=self.transport, timeout=self.timeout, headers=headers) as client:
            response = client.post(f"{self.base_url}/chat/completions", json=payload)
        if response.status_code >= 400:
            raise LLMError(response.status_code, response.text[:500])
        return response.json()

    # ------------------------------------------------------------------ model quirks (the adapter's job)
    def _adapt(self, messages: list[dict]) -> list[dict]:
        """Per-model adjustments, kept here so the agent and its prompt stay the same for every model."""
        suffix = next((s for prefix, s in MODEL_SYSTEM_SUFFIX.items() if self.model.startswith(prefix)), "")
        if not suffix:
            return messages
        return [{**m, "content": m["content"] + suffix} if m["role"] == "system" else m for m in messages]

    # ------------------------------------------------------------------ main entry
    def complete(self, messages: list[dict], tools: "ToolRegistryLike", allow_tools: bool = True) -> AssistantTurn:
        """One model step. `messages` are in the harness's neutral format (see loop.py)."""
        messages = self._adapt(messages)
        started = time.perf_counter()
        try:
            if not allow_tools:
                return self._prompted(messages, tools, allow_tools=False)
            if self.mode in ("auto", "native"):
                try:
                    return self._native(messages, tools)
                except LLMError as error:
                    if self.mode == "auto" and NO_TOOL_SUPPORT.search(error.body):
                        self.mode = "prompted"          # remember for the rest of this client's life
                    else:
                        raise
            return self._prompted(messages, tools, allow_tools=True)
        except LLMError as error:
            if error.status == 500 and REPEAT_ABORT.search(error.body):
                return AssistantTurn("", [], "prompted" if self.mode == "prompted" else "native", error.body[:300],
                                     time.perf_counter() - started,
                                     format_error="the reply was stopped because it kept repeating itself")
            raise

    # ------------------------------------------------------------------ native tool calling
    def _native(self, messages: list[dict], tools) -> AssistantTurn:
        payload = {"model": self.model, "messages": to_native_messages(messages), "tools": tools.native_specs(),
                   "temperature": self.temperature, "stream": False, "max_tokens": MAX_TOKENS}
        started = time.perf_counter()
        data = self._post(payload)
        latency = time.perf_counter() - started
        message = (data.get("choices") or [{}])[0].get("message") or {}
        calls, error = [], None
        for item in message.get("tool_calls") or []:
            fn = item.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args, raw_text = raw_args, None
            else:
                try:
                    args, raw_text = json.loads(raw_args or "{}"), None
                except json.JSONDecodeError:
                    args, raw_text, error = {}, raw_args, f"tool arguments are not valid JSON: {raw_args!r}"[:300]
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, id=item.get("id") or ToolCall("", {}).id,
                                  raw_arguments=raw_text))
        raw = json.dumps({k: v for k, v in message.items() if k not in ("reasoning", "reasoning_content")},
                         ensure_ascii=False)
        content = THINK_RE.sub("", message.get("content") or "").strip()
        return AssistantTurn(content=content if not calls else "",
                             tool_calls=calls, mode="native", raw=raw, latency_s=latency,
                             format_error=error, usage=data.get("usage") or {})

    # ------------------------------------------------------------------ prompted tool calling
    def _prompted(self, messages: list[dict], tools, allow_tools: bool) -> AssistantTurn:
        payload = {"model": self.model, "messages": to_prompted_messages(messages, tools, allow_tools),
                   "temperature": self.temperature, "stream": False, "max_tokens": MAX_TOKENS,
                   "response_format": {"type": "json_object"}}
        started = time.perf_counter()
        data = self._post(payload)
        latency = time.perf_counter() - started
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        turn = parse_prompted_reply(text, allow_tools)
        turn.latency_s, turn.usage = latency, data.get("usage") or {}
        return turn


class LLMError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status, self.body = status, body


# ---------------------------------------------------------------------- message conversion
# Neutral harness messages:
#   {"role": "system"|"user", "content": str}
#   {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
#   {"role": "tool", "tool_call_id": str, "name": str, "content": str}

def to_native_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "",
                        "tool_calls": [{"id": c.id, "type": "function",
                                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                                       for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


PROMPTED_PROTOCOL = """You can use tools. Reply with ONE JSON object and nothing else.
To call a tool:   {{"tool": "<tool name>", "arguments": {{ ... }}}}
To answer:        {{"final": "<your answer to the counsellor>"}}
Call at most one tool per reply. After a tool call you will receive its result and can continue.

Available tools:
{tools}"""

FINAL_ONLY_PROTOCOL = """You may not call any more tools. Reply with ONE JSON object and nothing else:
{"final": "<your answer to the counsellor, based on the tool results so far>"}"""


def to_prompted_messages(messages: list[dict], tools, allow_tools: bool) -> list[dict]:
    protocol = PROMPTED_PROTOCOL.format(tools=tools.prompt_description()) if allow_tools else FINAL_ONLY_PROTOCOL
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            out.append({"role": "system", "content": f"{m['content']}\n\n{protocol}"})
        elif m["role"] == "assistant":
            if m.get("tool_calls"):
                c = m["tool_calls"][0]
                out.append({"role": "assistant", "content": json.dumps({"tool": c.name, "arguments": c.arguments})})
            else:
                out.append({"role": "assistant", "content": json.dumps({"final": m["content"]})})
        elif m["role"] == "tool":
            # Not every chat template knows a "tool" role, so results go back as a user message.
            out.append({"role": "user", "content": f"Result of tool {m['name']}:\n{m['content']}"})
        else:
            out.append({"role": "user", "content": m["content"]})
    if not out or out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": protocol})
    return out


def _first_json_object(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start >= 0:   # the first balanced {...} that parses
        depth = 0
        for end in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                try:
                    value = json.loads(text[start:end + 1])
                    return value if isinstance(value, dict) else None
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


BROKEN_FINAL_RE = re.compile(r'\s*(?:```(?:json)?\s*)?\{\s*"final"\s*:\s*"(.+?[\"”]\s*\})', re.S)


def clean_final(text: str) -> str:
    """Small models sometimes leak the JSON wrapper into the answer ('...plan.”} Please ... {'): cut it off."""
    text = text.strip()
    cut = re.search(r"[\"”]\s*\}", text)
    if cut:
        text = text[:cut.start()]
    return text.rstrip(" {[\"”").strip()


def parse_prompted_reply(text: str, allow_tools: bool = True) -> AssistantTurn:
    obj = _first_json_object(text)
    turn = AssistantTurn(content="", tool_calls=[], mode="prompted", raw=text, latency_s=0.0)
    if obj is None and (broken := BROKEN_FINAL_RE.match(text)) and clean_final(broken.group(1)):
        # {"final": "...”} with a curly closing quote (seen with Gemma 3): the answer is clear, so keep it.
        turn.content = clean_final(broken.group(1))
    elif obj is None:
        turn.format_error = "reply is not a JSON object"
    elif allow_tools and isinstance(obj.get("tool"), str):
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
        turn.tool_calls = [ToolCall(name=obj["tool"], arguments=args)]
    elif isinstance(obj.get("final"), str):
        turn.content = clean_final(obj["final"])
    else:
        turn.format_error = "JSON has neither a 'tool' nor a 'final' key"
    return turn


class ToolRegistryLike:  # documentation only: what complete() needs from a registry
    def native_specs(self) -> list[dict]: ...
    def prompt_description(self) -> str: ...
