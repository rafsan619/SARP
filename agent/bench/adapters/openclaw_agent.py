"""OpenClaw, through `openclaw agent exec`: one isolated turn with temporary state that it deletes afterwards.

Only tools from configured MCP servers are allowed, so its shell, file, browser and web tools are never offered.
Our instructions go in AGENTS.md, the file OpenClaw reads its instructions from.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from worker import MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve

PROGRAM = Path(os.environ["BENCH_ENVS"]) / "openclaw" / "node_modules" / "openclaw" / "openclaw.mjs"
CONFIG = {
    "models": {"providers": {"ollama": {
        "baseUrl": MODEL_URL, "api": "ollama", "apiKey": "ollama-local", "timeoutSeconds": 280,
        "models": [{"id": MODEL, "name": MODEL, "contextWindow": 65536, "contextTokens": 65536, "maxTokens": 1024}]}}},
    "mcp": {"servers": {"sarp": {"url": TOOLS_URL, "transport": "streamable-http"}}},
    "tools": {"allow": ["bundle-mcp"], "toolSearch": False},     # offer our tools directly, nothing else
    "update": {"checkOnStart": False},
}


def run(message: str) -> str:
    with tempfile.TemporaryDirectory(prefix="openclaw-", ignore_cleanup_errors=True) as folder:
        work = Path(folder) / "workspace"
        work.mkdir()
        (work / "AGENTS.md").write_text(SYSTEM, encoding="utf-8")
        config, case = Path(folder) / "config.json", Path(folder) / "case.txt"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        case.write_text(message, encoding="utf-8")
        done = subprocess.run(["node", str(PROGRAM), "agent", "exec", "--message-file", str(case), "--cwd", str(work),
                               "--config", str(config), "--model", f"ollama/{MODEL}", "--code-mode", "direct",
                               "--thinking", "off", "--timeout", "280", "--json"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    start = done.stdout.find("{")
    if start < 0:
        raise RuntimeError(f"exit {done.returncode}: {(done.stderr or done.stdout)[-350:]}")
    reply = json.JSONDecoder().raw_decode(done.stdout[start:])[0]
    answer = reply.get("final") or "\n".join(p.get("text") or "" for p in reply.get("payloads") or [])
    if not reply.get("ok") and not answer:
        raise RuntimeError(f"{reply.get('status')}: {json.dumps(reply)[:350]}")
    return answer


serve(run)
