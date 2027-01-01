"""Shared loop for the adapters. Each adapter runs in its own agent's environment (not the project's), reads one
JSON task per line and answers with one marked JSON line, so anything a library prints is ignored."""
import json
import os
import sys
import traceback

MODEL = os.environ.get("BENCH_MODEL", "")
MODEL_URL = os.environ.get("BENCH_MODEL_URL", "http://127.0.0.1:11500")
TOOLS_URL = os.environ.get("BENCH_TOOLS_URL", "http://127.0.0.1:8765/mcp")
SYSTEM = os.environ.get("BENCH_SYSTEM", "")
MAX_CALLS = int(os.environ.get("BENCH_MAX_CALLS", "7"))     # model calls per task, like SARP-Agent's 6 steps + answer
MARK = "@@BENCH@@"


def send(data: dict) -> None:
    sys.stdout.write("\n" + MARK + json.dumps(data) + "\n")
    sys.stdout.flush()


def serve(answer) -> None:
    """answer(message) -> final text. Called once per task; it must build a fresh agent every time."""
    sys.stdin.reconfigure(encoding="utf-8")
    send({"ready": True})
    for line in sys.stdin:
        try:
            send({"answer": str(answer(json.loads(line)["message"]) or "")})
        except Exception as error:
            traceback.print_exc()
            send({"answer": "", "error": f"{type(error).__name__}: {error}"[:400]})
