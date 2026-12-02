"""Try the SARP-Agent harness from the command line and watch each step.

Run from the repository root (Ollama running):
    .venv\\Scripts\\python.exe -m agent.harness.demo "My student wants to study in Malaysia ..."
    .venv\\Scripts\\python.exe -m agent.harness.demo --model qwen3:8b --mode native "..."
Without a message it runs three built-in examples.
"""
from __future__ import annotations

import argparse
import json
import sys

from agent.harness.llm_client import ToolLLM
from agent.harness.loop import Agent
from agent.harness.sarp_tools import risk_tool, sarp_registry

EXAMPLES = [
    "My student has an HSC GPA of 4.5 out of 5 and wants a Business bachelor's in Malaysia for the January "
    "2027 intake. Budget is 12 lakh taka per year and she has shortlisted two universities, so her research "
    "level is Yes Medium. What is her risk of not continuing?",
    "Will my student continue with their plan to study in Canada?",
    "CGPA 3.1 out of 4, wants a master's in the UK for September 2027, budget 16-20K dollars a year, but has "
    "done no research at all yet. How risky is this case and what should I focus on?",
]


def show(result) -> None:
    for step in result.trace.steps:
        d = step.detail
        if step.kind == "llm":
            if d["tool_calls"]:
                for c in d["tool_calls"]:
                    print(f"  [{step.at_s:6.1f}s] LLM ({d['mode']}) -> calls {c['name']}({json.dumps(c['arguments'])})")
            elif d["format_error"]:
                print(f"  [{step.at_s:6.1f}s] LLM ({d['mode']}) -> unreadable reply: {d['format_error']}")
            else:
                print(f"  [{step.at_s:6.1f}s] LLM ({d['mode']}) -> final answer")
        elif step.kind == "tool":
            status = "ok" if d["ok"] else f"ERROR: {d['error']}"
            brief = {k: d["result"][k] for k in ("status", "continuation_probability", "risk_tier", "missing")
                     if k in (d["result"] or {})}
            print(f"  [{step.at_s:6.1f}s] tool {d['name']}: {status} {json.dumps(brief) if brief else ''}")
    print(f"\nAnswer ({result.stop_reason}):\n{result.answer}\n")
    print("Summary:", json.dumps(result.trace.summary()))
    if result.trace_path:
        print("Trace:", result.trace_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message", nargs="?", help="counsellor message (default: run the built-in examples)")
    parser.add_argument("--model", help="model name (default SARP_LLM_MODEL or gemma3:4b)")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint (default local Ollama)")
    parser.add_argument("--mode", default="auto", choices=["auto", "native", "prompted"])
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()

    print("Loading SARP-Net ...", file=sys.stderr)
    risk_tool()
    agent = Agent(ToolLLM(base_url=args.base_url, model=args.model, mode=args.mode), sarp_registry(),
                  max_steps=args.max_steps)
    for message in [args.message] if args.message else EXAMPLES:
        print("=" * 100, f"\nCounsellor: {message}\n")
        show(agent.run(message))


if __name__ == "__main__":
    main()
