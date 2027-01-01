"""The two shared services every benchmarked agent uses, and the log that scores it from the outside.

    tools   http://127.0.0.1:8765/mcp   the five SARP tools over MCP (Streamable HTTP), same descriptions,
                                        schemas and validation as SARP-Agent uses
    model   http://127.0.0.1:11500      passes model requests on to Ollama with the same settings for everyone

One task runs at a time: `begin()` clears the log, the agent works, `finish()` returns what it really did. No
agent's own report is needed, and no agent can reach anything else through these two addresses.
"""
from __future__ import annotations

import json
import os
import threading
import time

import httpx
import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from agent.harness.llm_client import MAX_TOKENS, MODEL_EXTRA_PAYLOAD
from agent.harness.sarp_tools import sarp_registry
from agent.harness.tools import ToolRegistry

TOOL_PORT = int(os.environ.get("BENCH_TOOL_PORT", 8765))      # other ports allow a wiring test during a real run
MODEL_PORT = int(os.environ.get("BENCH_MODEL_PORT", 11500))
TEMPERATURE = 0.1
MAX_CALLS = 7       # model calls with tools per task: SARP-Agent's input judge and its 6 steps
PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
# SARP-Agent states a known verdict with its questions, so the others get the same chance to finish their message.
ASK_NOTE = ("Your questions were sent to the counsellor. End your turn now: briefly say what you have found so far, "
            "then wait for the reply.")
CHAT_PATHS = ("v1/chat/completions", "api/chat")


def shown_schema(parameters: dict) -> dict:
    """The schema agents are shown. CrewAI loses every field of a schema with top-level allOf/oneOf rules, so those
    are left out for ALL agents (the descriptions state them in words); the server still enforces them."""
    return {k: v for k, v in parameters.items() if k not in ("allOf", "oneOf", "dependentRequired")}


class ShownRegistry(ToolRegistry):
    """SARP-Agent's own registry in the benchmark: it is shown the same schemas as everyone else."""

    def native_specs(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": shown_schema(t.parameters)}} for t in self.tools.values()]


class Log:
    """What the current agent did: tool calls and model calls, in order."""

    def __init__(self):
        self._lock = threading.Lock()
        self.begin()

    def begin(self) -> None:
        with self._lock:
            self.tools, self.llm, self.started = [], [], time.time()

    def finish(self) -> dict:
        with self._lock:
            return {"tools": list(self.tools), "llm": list(self.llm), "seconds": round(time.time() - self.started, 2)}

    def add(self, kind: str, entry: dict) -> None:
        with self._lock:
            getattr(self, kind).append({**entry, "at_s": round(time.time() - self.started, 2)})


# ---------------------------------------------------------------------- tools over MCP
def tool_app(log: Log, registry=None) -> FastAPI:
    registry = registry or sarp_registry()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def answer(message: dict) -> dict | None:
        method, params, mid = message.get("method"), message.get("params") or {}, message.get("id")
        if mid is None:                                    # a notification: nothing to reply
            return None
        if method == "initialize":
            wanted = params.get("protocolVersion")
            result = {"protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
                      "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "sarp", "version": "1.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": shown_schema(t.parameters)}
                                for t in registry.tools.values()]}
        elif method == "tools/call":
            name, arguments = params.get("name", ""), params.get("arguments") or {}
            r = registry.run(name, arguments)
            log.add("tools", {"name": name, "arguments": arguments, "ok": r.ok, "error": r.error,
                              "grounding_blocked": False, "result": r.content, "duration_s": round(r.duration_s, 3)})
            tool = registry.tools.get(name)
            text = ASK_NOTE if r.ok and tool.ends_turn else r.for_model()
            result = {"content": [{"type": "text", "text": text}], "isError": not r.ok}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @app.post("/mcp")
    def post(body: dict | list = Body(..., embed=False)):
        replies = [r for m in (body if isinstance(body, list) else [body]) if (r := answer(m)) is not None]
        if not replies:
            return Response(status_code=202)
        return JSONResponse(replies if isinstance(body, list) else replies[0])

    @app.api_route("/mcp", methods=["GET", "DELETE"])
    def no_stream():
        return Response(status_code=405, headers={"Allow": "POST"})

    return app


# ---------------------------------------------------------------------- model proxy
def same_settings(path: str, body: dict) -> dict:
    """Every agent gets the same temperature, reply limit and thinking mode, whatever it asked for."""
    extra = next((x for prefix, x in MODEL_EXTRA_PAYLOAD.items() if str(body.get("model", "")).startswith(prefix)), {})
    body = dict(body)
    if path == "api/chat":
        body["options"] = {**(body.get("options") or {}), "temperature": TEMPERATURE, "num_predict": MAX_TOKENS}
        body["options"].pop("num_ctx", None)               # the server's context length applies to everyone
        body["think"] = False if extra else body.get("think", False)
    else:
        body.pop("max_completion_tokens", None)
        body |= {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, **extra}
        if body.get("stream"):
            body["stream_options"] = {"include_usage": True}
    return body


def read_usage(path: str, raw: bytes) -> dict:
    """Token counts from a whole or streamed reply, in either of Ollama's formats."""
    usage = {"prompt_tokens": None, "completion_tokens": None}
    for line in raw.decode("utf-8", "replace").splitlines():
        line = line.removeprefix("data:").strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("usage"):
            usage = {k: d["usage"].get(k) for k in usage}
        elif "prompt_eval_count" in d or d.get("done"):
            usage = {"prompt_tokens": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count")}
    return usage


def tool_names(body: dict) -> list[str]:
    return [(t.get("function") or t).get("name") or t.get("type", "?") for t in body.get("tools") or []]


def model_app(log: Log, ollama_url: str, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    client = httpx.AsyncClient(base_url=ollama_url, timeout=600, transport=transport)

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def forward(path: str, request: Request):
        raw = await request.body()
        chat = request.method == "POST" and path in CHAT_PATHS
        if request.method == "POST" and not chat and path != "api/show":
            return JSONResponse({"error": f"{path} is not available in the benchmark"}, status_code=404)
        started, body = time.time(), {}
        if chat:
            body = same_settings(path, json.loads(raw))
            if len(log.llm) >= MAX_CALLS:                  # backstop: from here on the agent can only answer
                body.pop("tools", None)
                body.pop("tool_choice", None)
            raw = json.dumps(body).encode()
        upstream = await client.send(client.build_request(request.method, f"/{path}", content=raw or None,
                                                          headers={"Content-Type": "application/json"}), stream=True)

        async def relay():
            parts = []
            try:
                async for chunk in upstream.aiter_bytes():
                    parts.append(chunk)
                    yield chunk
            finally:
                await upstream.aclose()
                if chat:
                    system = " ".join(str(m.get("content")) for m in body.get("messages", []) if m.get("role") == "system")
                    log.add("llm", {"status": upstream.status_code, "model": body.get("model"),
                                    "seconds": round(time.time() - started, 2), "tools_offered": tool_names(body),
                                    "messages": len(body.get("messages", [])), "system_chars": len(system),
                                    "error": b"".join(parts)[:300].decode("utf-8", "replace")
                                    if upstream.status_code >= 400 else None,
                                    **read_usage(path, b"".join(parts))})

        return StreamingResponse(relay(), status_code=upstream.status_code,
                                 media_type=upstream.headers.get("content-type"))

    return app


class Hub:
    """Both services running in this process, on this PC only."""

    def __init__(self, ollama_url: str):
        self.log = Log()
        apps = ((tool_app(self.log), TOOL_PORT), (model_app(self.log, ollama_url), MODEL_PORT))
        self.servers = [uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
                        for app, port in apps]

    def __enter__(self) -> "Hub":
        for server in self.servers:
            threading.Thread(target=server.run, daemon=True).start()
        deadline = time.time() + 20
        while not all(s.started for s in self.servers):
            if time.time() > deadline:
                raise RuntimeError(f"ports {TOOL_PORT} and {MODEL_PORT} must be free")
            time.sleep(0.05)
        return self

    def __exit__(self, *_):
        for server in self.servers:
            server.should_exit = True
