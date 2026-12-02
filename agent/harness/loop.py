"""The agent loop: the model decides, the harness acts, the result goes back, repeat.

    input guard           off-topic / misuse / injection -> fixed refusal, the LLM is never called
    while steps < max_steps:
        reply = LLM(messages, tools)
        tool calls  -> argument grounding (values must come from the counsellor), validate, run,
                       add results to the messages, continue; ask_counsellor ends the turn
        no tool call -> final answer
    step limit          -> one last LLM call without tools forces an answer
    output grounding    -> figures not found in tool results: one rewrite, then those sentences are removed

Nothing here decides WHICH tool to run: that choice is the model's. The harness enforces the rules around
it and records every step in a trace for the evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agent.harness.guardrails import (GROUNDING_ERROR, OUTPUT_RETRY, ArgumentGrounder, InputGuard,
                                      OutputGrounder)
from agent.harness.llm_client import ToolLLM
from agent.harness.tools import ToolRegistry, ToolResult
from agent.harness.trace import Trace

SYSTEM_PROMPT = """You are SARP-Agent, an assistant for study-abroad counsellors at a Bangladeshi education agency.
A counsellor describes a student; you work out the case with your tools and tell the counsellor what to do next.

How to work:
- Get facts only from tools. Never invent a probability, risk level, statistic, amount or deadline.
- Use only details the counsellor actually gave. If something you need is missing, call ask_counsellor. Never guess.
- check_eligibility: for whether the student can apply, what the problems are and what to do next. Pass the
  counsellor's own words.
- predict_continuation: for the chance the student continues with the plan (needs GPA, country, budget,
  research level and intake). For a budget in taka or lakh, pass the amount and unit; do not convert it yourself.
- search_past_cases: to support your advice with similar real cases (pass the problem types you found).
- get_evidence: to explain why a factor (due diligence, political phase, budget...) matters.
- If a tool returns an error, read it and call the tool again with the fix, or call ask_counsellor.
- Never describe a tool call you are going to make: make it. Keep calling tools until you have what you need,
  then give the final answer. Do not tell the counsellor to "ask the counsellor": call ask_counsellor.

Final answer: short and practical. The result, the main problems or reasons, and the next steps for the
counsellor. Mention a past case if it helps. You only handle study-abroad counselling."""

FORMAT_RETRY = "Your last reply could not be read ({error}). Reply again following the required format exactly."
NARRATION_RETRY = ("You described using {tools} instead of calling it. Do not describe tool calls: call the tool "
                   "now, or give your final answer to the counsellor without mentioning tools.")


@dataclass
class AgentResult:
    answer: str
    stop_reason: str      # answered | asked_counsellor | step_limit | format_errors | refused_<category>
    trace: Trace
    trace_path: Path | None = None
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, llm: ToolLLM, tools: ToolRegistry, system_prompt: str = SYSTEM_PROMPT,
                 max_steps: int = 6, max_format_errors: int = 2, max_narrations: int = 1, save_traces: bool = True,
                 trace_dir: Path | None = None, input_guard: InputGuard | None = None,
                 grounder: ArgumentGrounder | None = None, output_grounder: OutputGrounder | None = None):
        self.llm, self.tools, self.system_prompt = llm, tools, system_prompt
        self.max_steps, self.max_format_errors, self.max_narrations = max_steps, max_format_errors, max_narrations
        self.save_traces, self.trace_dir = save_traces, trace_dir
        self.input_guard, self.grounder, self.output_grounder = input_guard, grounder, output_grounder

    @classmethod
    def guarded(cls, llm: ToolLLM, tools: ToolRegistry, judge: bool = True, **kw) -> "Agent":
        """The full SARP-Agent: all guardrails on (the LLM judge decides unclear inputs if judge=True)."""
        from agent.harness.guardrails import llm_judge
        return cls(llm, tools, input_guard=InputGuard(llm_judge(llm) if judge else None),
                   grounder=ArgumentGrounder(), output_grounder=OutputGrounder(), **kw)

    # ------------------------------------------------------------------ run
    def run(self, user_message: str, history: list[dict] | None = None) -> AgentResult:
        trace = Trace(model=self.llm.model, user_message=user_message)
        history = list(history or [])
        context = "\n".join(m["content"] for m in history + [{"role": "user", "content": user_message}]
                            if m["role"] == "user")

        if self.input_guard is not None:
            decision = self.input_guard.check(user_message, in_conversation=any(m["role"] == "user" for m in history))
            trace.add("guard", stage="input", allowed=decision.allowed, category=decision.category,
                      reason=decision.reason, decided_by=decision.decided_by)
            trace.guard = {"category": decision.category, "decided_by": decision.decided_by}
            if not decision.allowed:
                return self._finish(trace, decision.reply, f"refused_{decision.category}",
                                    history + [{"role": "user", "content": user_message}])

        messages = [{"role": "system", "content": self.system_prompt}, *history,
                    {"role": "user", "content": user_message}]
        answer, stop, format_errors, narrations, tool_results = None, None, 0, 0, []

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
                named = [n for n in self.tools.names() if n in turn.content]
                if named and narrations < self.max_narrations:
                    # The model described a tool call instead of making it: send it back once.
                    narrations += 1
                    trace.narrated_tool_calls += 1
                    trace.add("guard", stage="narrated_tool_call", tools=named)
                    messages.append({"role": "assistant", "content": turn.content})
                    messages.append({"role": "user", "content": NARRATION_RETRY.format(tools=", ".join(named))})
                    continue
                answer, stop = turn.content, "answered"
                break
            messages.append({"role": "assistant", "content": "", "tool_calls": turn.tool_calls})
            for call in turn.tool_calls:
                result = self._run_tool(call, context, trace)
                if result.ok:
                    tool_results.append({"tool": call.name, "result": result.content})
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                 "content": result.for_model()})
                tool = self.tools.tools.get(call.name)
                if result.ok and tool is not None and tool.ends_turn:
                    from agent.harness.sarp_tools import format_questions
                    answer, stop = format_questions(result.content), "asked_counsellor"
                    break
            if stop == "asked_counsellor":
                break

        if answer is None:   # step limit or repeated format errors: force a final answer without tools
            stop = stop or "step_limit"
            turn = self._call_llm(messages, trace, allow_tools=False)
            answer = turn.content or "I could not complete this case. Please check the details and try again."

        if stop in ("answered", "step_limit") and self.output_grounder is not None:
            answer = self._ground_output(answer, tool_results, context, messages, trace)
        return self._finish(trace, answer, stop, messages)

    # ------------------------------------------------------------------ helpers
    def _run_tool(self, call, context: str, trace: Trace) -> ToolResult:
        problems = self.grounder.check(call.name, call.arguments, context) if self.grounder else []
        if problems:
            result = ToolResult(call.name, False, {"ungrounded": problems},
                                error=GROUNDING_ERROR.format(problems="; ".join(problems)))
            trace.grounding_blocks += 1
        else:
            result = self.tools.run(call.name, call.arguments)
        trace.tool_calls += 1
        trace.tool_errors += 0 if result.ok else 1
        trace.add("tool", name=call.name, arguments=call.arguments, ok=result.ok, error=result.error,
                  grounding_blocked=bool(problems), result=result.content, duration_s=round(result.duration_s, 3))
        return result

    def _ground_output(self, answer: str, tool_results: list, context: str, messages: list, trace: Trace) -> str:
        bad = self.output_grounder.ungrounded(answer, tool_results, context)
        trace.add("guard", stage="output", ungrounded=bad)
        if not bad:
            return answer
        trace.output_ungrounded += len(bad)
        retry = messages + [{"role": "assistant", "content": answer},
                            {"role": "user", "content": OUTPUT_RETRY.format(bad=", ".join(bad))}]
        turn = self._call_llm(retry, trace, allow_tools=False)
        rewritten = turn.content or answer
        still = self.output_grounder.ungrounded(rewritten, tool_results, context)
        trace.add("guard", stage="output_retry", ungrounded=still)
        if still:
            rewritten = self.output_grounder.strip(rewritten, still) or "Please see the tool results above."
            trace.add("guard", stage="output_strip", removed=still)
        return rewritten

    def _finish(self, trace: Trace, answer: str, stop: str, messages: list) -> AgentResult:
        trace.final_answer, trace.stop_reason = answer, stop
        trace.add("stop", reason=stop)
        path = trace.save(self.trace_dir) if self.save_traces else None
        messages = list(messages) + [{"role": "assistant", "content": answer}]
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
