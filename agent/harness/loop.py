"""The agent loop: the model decides, the harness acts, the result goes back, repeat.

    while steps < max_steps:
        reply = LLM(messages, tools)
        if reply has tool calls:  validate + run each tool, add the results to messages, continue
        else:                     that is the final answer, stop
    if the step limit is reached: one last LLM call without tools forces a final answer

Nothing here decides WHICH tool to run: that choice is the model's. The harness only enforces the
rules around it (valid arguments, known tools, a step limit) and records everything in a trace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agent.harness.llm_client import ToolLLM
from agent.harness.tools import ToolRegistry
from agent.harness.trace import Trace

SYSTEM_PROMPT = """You are SARP-Agent, an assistant for study-abroad counsellors at a Bangladeshi education agency.
A counsellor describes a student; you help them judge the case and decide what to do next.

Rules:
- Use your tools to get facts. Never invent a probability, risk level or statistic: they must come from a tool result.
- If a tool needs details the counsellor has not given, ask the counsellor for exactly those details.
- If a tool returns an error, read it, fix the arguments, or ask the counsellor.
- Keep the final answer short and practical: the result, the main reasons, and the next step for the counsellor.
- You only help with study-abroad counselling cases."""

FORMAT_RETRY = ("Your last reply could not be read ({error}). Reply again following the required format exactly.")


@dataclass
class AgentResult:
    answer: str
    stop_reason: str                   # "answered" | "step_limit" | "format_errors"
    trace: Trace
    trace_path: Path | None = None
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, llm: ToolLLM, tools: ToolRegistry, system_prompt: str = SYSTEM_PROMPT,
                 max_steps: int = 6, max_format_errors: int = 2, save_traces: bool = True,
                 trace_dir: Path | None = None):
        self.llm, self.tools, self.system_prompt = llm, tools, system_prompt
        self.max_steps, self.max_format_errors = max_steps, max_format_errors
        self.save_traces, self.trace_dir = save_traces, trace_dir

    def run(self, user_message: str, history: list[dict] | None = None) -> AgentResult:
        trace = Trace(model=self.llm.model, user_message=user_message)
        messages = [{"role": "system", "content": self.system_prompt}, *(history or []),
                    {"role": "user", "content": user_message}]
        answer, stop = None, None
        format_errors = 0

        for _ in range(self.max_steps):
            turn = self._call_llm(messages, trace, allow_tools=True)
            if turn.format_error:
                format_errors += 1
                trace.format_errors += 1
                if format_errors > self.max_format_errors:
                    stop = "format_errors"
                    break
                messages.append({"role": "user", "content": FORMAT_RETRY.format(error=turn.format_error)})
                continue
            if not turn.tool_calls:
                answer, stop = turn.content, "answered"
                break
            messages.append({"role": "assistant", "content": "", "tool_calls": turn.tool_calls})
            for call in turn.tool_calls:
                result = self.tools.run(call.name, call.arguments)
                trace.tool_calls += 1
                trace.tool_errors += 0 if result.ok else 1
                trace.add("tool", name=call.name, arguments=call.arguments, ok=result.ok, error=result.error,
                          result=result.content, duration_s=round(result.duration_s, 3))
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                 "content": result.for_model()})

        if answer is None:   # step limit or repeated format errors: force a final answer without tools
            stop = stop or "step_limit"
            turn = self._call_llm(messages, trace, allow_tools=False)
            answer = turn.content or "I could not complete this case. Please check the details and try again."

        trace.final_answer, trace.stop_reason = answer, stop
        trace.add("stop", reason=stop)
        path = trace.save(self.trace_dir) if self.save_traces else None
        messages.append({"role": "assistant", "content": answer})
        return AgentResult(answer, stop, trace, path, messages)

    def _call_llm(self, messages: list[dict], trace: Trace, allow_tools: bool):
        turn = self.llm.complete(messages, self.tools, allow_tools=allow_tools)
        trace.llm_calls += 1
        trace.llm_seconds += turn.latency_s
        trace.mode = trace.mode or turn.mode
        trace.add("llm", mode=turn.mode, latency_s=round(turn.latency_s, 3), allow_tools=allow_tools,
                  tool_calls=[{"name": c.name, "arguments": c.arguments} for c in turn.tool_calls],
                  answer=turn.content or None, format_error=turn.format_error, raw=turn.raw[:4000])
        return turn
