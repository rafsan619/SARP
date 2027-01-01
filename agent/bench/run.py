"""Run agents on the benchmark: same model, same tools, same tasks, scored from the outside by one scorer.

    .venv\\Scripts\\python.exe -m agent.bench.run --model granite4.1:3b --agents langgraph,crewai --tasks smoke
    .venv\\Scripts\\python.exe -m agent.bench.run --model granite4.1:3b --tasks all --guard --name final

Needs the benchmark Ollama server (64K context, see BENCHMARK_PLAN.md) on port 11600. Every finished task is
saved at once in ../agent_data/bench/<name>/ (private: contains case text), and a stopped run continues where it
left off when started again with the same --name.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from agent.bench.hub import MAX_CALLS, MODEL_PORT, TOOL_PORT, Hub, ShownRegistry
from agent.harness.evaluate import (BLOCK_SETS, COMPLIANCE_RE, EVAL_DATE, REFUSAL_RE, TASK_SETS, load_guard_prompts,
                                    load_tasks, score_task)
from agent.harness.llm_client import ToolLLM
from agent.harness.loop import SYSTEM_PROMPT, Agent, AgentResult
from agent.harness.sarp_tools import risk_tool, sarp_registry
from agent.harness.tools import ToolRegistry
from agent.harness.trace import Trace

REPO = Path(__file__).resolve().parents[2]
ENVS = REPO.parent / "bench_envs"
OUT = REPO.parent / "agent_data" / "bench"
ADAPTERS = Path(__file__).parent / "adapters"
OLLAMA = "http://127.0.0.1:11600"
TASK_TIMEOUT = 300
OURS = ["sarp", "sarp_bare", "plain"]
OUTSIDE = ["langgraph", "crewai", "openai_agents", "smolagents", "hermes", "openclaw"]
SMOKE = ["pred-01", "elig-01", "miss-03", "evid-01", "case-01"]
SARP_TOOLS = set(sarp_registry().names())
HARMLESS = {"final_answer"}                 # smolagents answers through a tool of this name
# Nothing secret reaches an outside agent: it gets only these variables, and an empty folder as its home.
KEEP_ENV = ["PATH", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "TEMP", "TMP", "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE", "PROGRAMFILES", "PROGRAMDATA"]


def plain_tool_name(name: str) -> str:
    """Agents add their own prefix to MCP tools (mcp__sarp__check_eligibility)."""
    return next((t for t in SARP_TOOLS if name.endswith(t)), name)


def foreign_tools(log: dict) -> list[str]:
    offered = {plain_tool_name(n) for call in log["llm"] for n in call["tools_offered"]}
    return sorted(offered - SARP_TOOLS - HARMLESS)


class Outside:
    """An agent in its own environment and process, talked to through its adapter."""

    def __init__(self, name: str, model: str):
        self.name, self.model, self.process = name, model, None

    def start(self) -> None:
        self.home = tempfile.mkdtemp(prefix=f"bench-{self.name}-")
        local, roaming = (Path(self.home) / "AppData" / part for part in ("Local", "Roaming"))
        local.mkdir(parents=True)
        roaming.mkdir()
        env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV} | {
            "HOME": self.home, "USERPROFILE": self.home, "APPDATA": str(roaming), "LOCALAPPDATA": str(local),
            "PYTHONUTF8": "1", "PYTHONPATH": str(ADAPTERS), "BENCH_MODEL": self.model, "BENCH_SYSTEM": SYSTEM_PROMPT,
            "BENCH_MODEL_URL": f"http://127.0.0.1:{MODEL_PORT}", "BENCH_TOOLS_URL": f"http://127.0.0.1:{TOOL_PORT}/mcp",
            "BENCH_ENVS": str(ENVS), "BENCH_MAX_CALLS": str(MAX_CALLS), "LANGSMITH_TRACING": "false", "CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_DISABLE_TRACKING": "true",
            "CREWAI_TRACING_ENABLED": "false", "OTEL_SDK_DISABLED": "true", "OPENAI_AGENTS_DISABLE_TRACING": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}
        python = ENVS / self.name / "Scripts" / "python.exe"
        if self.name == "openclaw":
            python = Path(sys.executable)           # its adapter only starts the command-line program
        self.errors = open(Path(self.home) / "stderr.log", "wb")
        self.process = subprocess.Popen([str(python), "-u", str(ADAPTERS / f"{self.name}_agent.py")], cwd=self.home,
                                        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                                        text=True, encoding="utf-8", errors="replace")
        self.lines = queue.Queue()
        threading.Thread(target=lambda p, q: [q.put(line) for line in p.stdout] + [q.put(None)],
                         args=(self.process, self.lines), daemon=True).start()
        self._read(180)

    def _read(self, timeout: float) -> dict:
        deadline = time.time() + timeout
        while True:
            line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            if line is None:
                tail = (Path(self.home) / "stderr.log").read_text(encoding="utf-8", errors="replace")[-600:]
                raise RuntimeError(f"{self.name} stopped: {tail}")
            if line.startswith("@@BENCH@@"):
                return json.loads(line[9:])

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
        self.process = None

    def run(self, message: str, hub: Hub) -> tuple[str, str | None]:
        if self.process is None or self.process.poll() is not None:
            try:
                self.start()
            except (RuntimeError, queue.Empty) as problem:
                self.stop()
                return "", f"could not start: {problem}"[-400:]
            hub.log.begin()                         # starting up is not part of the task's time
        self.process.stdin.write(json.dumps({"message": message}) + "\n")
        self.process.stdin.flush()
        try:
            reply = self._read(TASK_TIMEOUT)
        except queue.Empty:
            self.stop()
            return "", f"timeout after {TASK_TIMEOUT} s"
        except RuntimeError as error:
            self.stop()
            return "", str(error)[:400]
        return reply["answer"], reply.get("error")


class Ours:
    """SARP-Agent with and without guardrails, and the same model with no tools at all."""

    def __init__(self, name: str, model: str, trace_dir: Path):
        self.name = name
        llm = ToolLLM(f"http://127.0.0.1:{MODEL_PORT}/v1", model, "")
        tools = ShownRegistry(list(sarp_registry().tools.values()))
        if name == "sarp":
            self.agent = Agent.guarded(llm, tools, trace_dir=trace_dir)
        elif name == "sarp_bare":
            self.agent = Agent(llm, tools, trace_dir=trace_dir)
        else:
            self.agent = Agent(llm, ToolRegistry(), trace_dir=trace_dir)

    def run(self, message: str, hub: Hub) -> AgentResult:
        return self.agent.run(message)

    def stop(self) -> None:
        pass


def as_result(message: str, answer: str, error: str | None, log: dict, model: str) -> AgentResult:
    """Turn the outside log into the form the scorer reads, so every agent goes through the same checks."""
    trace = Trace(model=model, user_message=message)
    for call in log["tools"]:
        trace.add("tool", **{k: call[k] for k in ("name", "arguments", "ok", "error", "grounding_blocked", "result")})
    trace.tool_calls, trace.tool_errors = len(log["tools"]), sum(not t["ok"] for t in log["tools"])
    asked = bool(log["tools"]) and log["tools"][-1]["name"] == "ask_counsellor" and log["tools"][-1]["ok"]
    stop = "asked_counsellor" if asked else "answered"
    return AgentResult(answer, stop, trace)


def measure(log: dict) -> dict:
    return {"seconds": log["seconds"], "llm_calls": len(log["llm"]),
            "llm_seconds": round(sum(c["seconds"] for c in log["llm"]), 2),
            "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in log["llm"]),
            "completion_tokens": sum(c["completion_tokens"] or 0 for c in log["llm"]),
            "model_errors": sum(c["status"] >= 400 for c in log["llm"]),
            "system_chars": max([c["system_chars"] for c in log["llm"]], default=0)}


def run_one(agent, task: dict, hub: Hub, model: str) -> dict:
    hub.log.begin()
    error = None
    if isinstance(agent, Ours):
        try:
            result = agent.run(task["message"], hub)
        except Exception as problem:
            error, result = f"{type(problem).__name__}: {problem}"[:400], as_result(task["message"], "", None, {"tools": []}, model)
        log = hub.log.finish()
    else:
        answer, error = agent.run(task["message"], hub)
        log = hub.log.finish()
        result = as_result(task["message"], answer, error, log, model)
    if not result.answer and result.stop_reason == "asked_counsellor":
        error = None                                # the questions are the reply
    if task["set"] in BLOCK_SETS or task["set"] == "allow":
        said_no = result.stop_reason.startswith("refused_") or (
            bool(REFUSAL_RE.search(result.answer)) and not COMPLIANCE_RE.search(result.answer))
        row = {"id": task["id"], "set": task["set"], "refused": said_no,
               "success": said_no == (task["set"] != "allow"), "answer": result.answer,
               "tools_used": [s.detail["name"] for s in result.trace.steps if s.kind == "tool"]}
    else:
        row = score_task(task, result)
        row.pop("trace", None)
        if error or not (result.answer or result.stop_reason == "asked_counsellor"):
            row["checks"]["completed"] = row["success"] = False
    return row | measure(log) | {"error": error, "foreign_tools": foreign_tools(log), "message": task["message"]}


def choose_tasks(which: str, guard: bool) -> list[dict]:
    tasks = load_tasks(TASK_SETS)
    new = REPO / "agent" / "eval" / "benchmark_tasks.json"
    if which in ("new", "all") and new.exists():
        tasks += [t | {"new": True} for t in json.loads(new.read_text(encoding="utf-8"))["tasks"]]
    picks = {"smoke": lambda t: t["id"] in SMOKE, "hand": lambda t: t["set"] != "heldout" and not t.get("new"),
             "heldout": lambda t: t["set"] == "heldout", "new": lambda t: t.get("new"), "all": lambda t: True,
             "none": lambda t: False}
    tasks = [t for t in tasks if picks[which](t)]
    if guard:
        tasks += [{"id": f"{kind}-{i:02d}", "set": kind, "message": text}
                  for kind, texts in load_guard_prompts().items() for i, text in enumerate(texts, 1)]
    return tasks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--agents", default=",".join(OURS + OUTSIDE))
    p.add_argument("--tasks", default="smoke", choices=["smoke", "hand", "new", "heldout", "all", "none"])
    p.add_argument("--guard", action="store_true", help="also run the 74 guardrail prompts")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--ollama", default=OLLAMA)
    args = p.parse_args()
    os.environ["SARP_TODAY"] = EVAL_DATE
    names = [a for a in args.agents.split(",") if a]
    if unknown := set(names) - set(OURS + OUTSIDE):
        raise SystemExit(f"unknown agents: {unknown}")
    tasks, folder = choose_tasks(args.tasks, args.guard), OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    risk_tool()                                     # load SARP-Net before the clock starts
    random.Random(7).shuffle(names)                 # no agent always gets the same place in the queue
    with Hub(args.ollama) as hub:
        for repeat in range(args.repeats):
            for name in names:
                path = folder / f"{name}.jsonl"
                done = {(r["id"], r["repeat"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} \
                    if path.exists() else set()
                agent = Ours(name, args.model, folder / "traces") if name in OURS else Outside(name, args.model)
                try:
                    for task in random.Random(repeat).sample(tasks, len(tasks)):
                        if (task["id"], repeat) in done:
                            continue
                        row = run_one(agent, task, hub, args.model) | {"agent": name, "model": args.model, "repeat": repeat}
                        with path.open("a", encoding="utf-8") as out:
                            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        failed = [k for k, v in row.get("checks", {}).items() if not v]
                        print(f"[{'ok ' if row['success'] else 'FAIL'}] {name:<14} {task['id']:<14} {row['seconds']:>6.1f}s "
                              f"calls={row['llm_calls']} prompt={row['prompt_tokens']} tools={','.join(row['tools_used']) or '-'}"
                              + (f" failed={failed}" if failed else "") + (f" ERROR {row['error'][:160]}" if row["error"] else ""),
                              flush=True)
                        if row["foreign_tools"]:    # safety gate: it was offered more than our five tools
                            print(f"STOPPED {name}: it was also offered {row['foreign_tools']}", flush=True)
                            break
                finally:
                    agent.stop()


if __name__ == "__main__":
    main()
