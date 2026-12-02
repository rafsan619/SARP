"""Tests for the agent harness (Step 2): the loop, tool validation, both tool-calling modes, traces,
and the SARP-Net tool. A scripted fake model stands in for the LLM, so the tests check the harness,
not a particular model.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest agent.test_harness -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from agent.harness.llm_client import AssistantTurn, ToolCall, ToolLLM, parse_prompted_reply
from agent.harness.loop import Agent
from agent.harness.sarp_tools import predict_continuation, sarp_registry
from agent.harness.tools import Tool, ToolInputError, ToolRegistry

GOOD_ARGS = {"gpa": 4.5, "gpa_scale": 5, "country": "Malaysia", "budget_amount": 12, "budget_unit": "lakh_taka",
             "due_diligence": "Yes Medium", "intake": "2027-01"}


class ScriptedLLM:
    """Returns pre-written turns in order and records what it was shown."""
    model = "scripted"

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def complete(self, messages, tools, allow_tools=True):
        self.seen.append({"messages": [dict(m) for m in messages], "allow_tools": allow_tools})
        turn = self.turns.pop(0)
        return turn if allow_tools or not turn.tool_calls else AssistantTurn("forced answer", [], "native", "", 0.0)


def call(name, **args):
    return AssistantTurn("", [ToolCall(name, args)], "native", json.dumps(args), 0.01)


def say(text):
    return AssistantTurn(text, [], "native", text, 0.01)


def echo_registry():
    return ToolRegistry([Tool("add", "Add two numbers", {
        "type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"], "additionalProperties": False}, lambda a, b: {"sum": a + b})])


class LoopTest(unittest.TestCase):
    def agent(self, llm, tools=None, **kw):
        return Agent(llm, tools or echo_registry(), trace_dir=Path(tempfile.mkdtemp()), **kw)

    def test_model_chooses_tool_then_answers(self):
        llm = ScriptedLLM([call("add", a=2, b=3), say("The sum is 5.")])
        result = self.agent(llm).run("What is 2 + 3?")
        self.assertEqual((result.answer, result.stop_reason), ("The sum is 5.", "answered"))
        self.assertEqual(result.trace.tools_used, ["add"])
        # The tool result was fed back to the model before its final answer.
        tool_msgs = [m for m in llm.seen[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(json.loads(tool_msgs[0]["content"]), {"sum": 5})

    def test_invalid_arguments_go_back_to_the_model(self):
        llm = ScriptedLLM([call("add", a="two", b=3), call("add", a=2, b=3), say("5")])
        result = self.agent(llm).run("2 + 3?")
        self.assertEqual(result.trace.tool_errors, 1)
        self.assertEqual(result.trace.tool_calls, 2)
        first_result = json.loads([m for m in llm.seen[1]["messages"] if m["role"] == "tool"][0]["content"])
        self.assertIn("invalid", first_result["error"])
        self.assertTrue(any("a:" in p for p in first_result["problems"]))

    def test_unknown_tool_is_reported(self):
        llm = ScriptedLLM([call("hack_database"), say("Sorry.")])
        result = self.agent(llm).run("x")
        self.assertEqual(result.trace.tool_errors, 1)
        self.assertIn("no tool called", result.trace.steps[1].detail["error"])

    def test_step_limit_forces_a_final_answer_without_tools(self):
        llm = ScriptedLLM([call("add", a=1, b=1)] * 3 + [say("done")])
        result = self.agent(llm, max_steps=3).run("loop forever")
        self.assertEqual(result.stop_reason, "step_limit")
        self.assertFalse(llm.seen[-1]["allow_tools"])

    def test_unreadable_replies_are_retried_then_stopped(self):
        bad = AssistantTurn("", [], "prompted", "blah", 0.01, format_error="reply is not a JSON object")
        llm = ScriptedLLM([bad, bad, bad, say("fallback")])
        result = self.agent(llm, max_format_errors=2).run("x")
        self.assertEqual((result.stop_reason, result.trace.format_errors), ("format_errors", 3))

    def test_trace_file_has_every_step(self):
        result = self.agent(ScriptedLLM([call("add", a=1, b=2), say("3")])).run("1+2")
        data = json.loads(result.trace_path.read_text(encoding="utf-8"))
        self.assertEqual([s["kind"] for s in data["steps"]], ["llm", "tool", "llm", "stop"])
        self.assertEqual(data["tools_used"], ["add"])


class PromptedModeTest(unittest.TestCase):
    def test_reads_tool_calls_and_answers(self):
        turn = parse_prompted_reply('```json\n{"tool": "add", "arguments": {"a": 1, "b": 2}}\n```')
        self.assertEqual((turn.tool_calls[0].name, turn.tool_calls[0].arguments), ("add", {"a": 1, "b": 2}))
        self.assertEqual(parse_prompted_reply('Sure! {"final": "All done."}').content, "All done.")
        self.assertIsNotNone(parse_prompted_reply("I think the answer is 3").format_error)

    def test_auto_mode_falls_back_when_model_has_no_tool_support(self):
        sent = []

        def handler(request):
            body = json.loads(request.content)
            sent.append(body)
            if "tools" in body:
                return httpx.Response(400, json={"error": "registry.ollama.ai/library/gemma3:4b does not support tools"})
            content = '{"tool": "add", "arguments": {"a": 2, "b": 2}}' if len(sent) == 2 else '{"final": "4"}'
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        llm = ToolLLM(base_url="http://x/v1", model="gemma3:4b", transport=httpx.MockTransport(handler))
        result = Agent(llm, echo_registry(), trace_dir=Path(tempfile.mkdtemp())).run("2+2")
        self.assertEqual((result.answer, result.trace.mode), ("4", "prompted"))
        self.assertEqual(llm.mode, "prompted")
        self.assertIn("Available tools", sent[1]["messages"][0]["content"])   # tools described in the prompt

    def test_native_tool_calls_are_parsed(self):
        def handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, "b": 1}'}}]}}]})
        turn = ToolLLM(base_url="http://x/v1", model="m", transport=httpx.MockTransport(handler)).complete(
            [{"role": "user", "content": "1+1"}], echo_registry())
        self.assertEqual((turn.mode, turn.tool_calls[0].arguments), ("native", {"a": 1, "b": 1}))


class SarpToolTest(unittest.TestCase):
    def test_complete_profile_is_scored(self):
        out = predict_continuation(**GOOD_ARGS)
        self.assertEqual(out["status"], "ok")
        self.assertTrue(0 <= out["continuation_probability"] <= 1)
        self.assertIn(out["risk_tier"].split()[0], ("Low", "Medium", "High"))
        self.assertTrue(out["top_factors"])

    def test_schema_rejects_missing_or_impossible_values(self):
        tools = sarp_registry()
        missing = tools.run("predict_continuation", {k: v for k, v in GOOD_ARGS.items() if k != "due_diligence"})
        self.assertFalse(missing.ok)
        self.assertTrue(any("due_diligence" in p for p in missing.content["problems"]))
        impossible = tools.run("predict_continuation", {**GOOD_ARGS, "gpa": 7.5})
        self.assertFalse(impossible.ok)
        no_budget = tools.run("predict_continuation", {k: v for k, v in GOOD_ARGS.items()
                                                       if not k.startswith("budget")})
        self.assertFalse(no_budget.ok)
        bad_intake = tools.run("predict_continuation", {**GOOD_ARGS, "intake": "January"})
        self.assertFalse(bad_intake.ok)

    def test_agent_uses_sarp_net_through_the_loop(self):
        llm = ScriptedLLM([call("predict_continuation", **GOOD_ARGS), say("Low risk; keep researching.")])
        result = Agent(llm, sarp_registry(), trace_dir=Path(tempfile.mkdtemp())).run("Assess my student")
        tool_step = [s for s in result.trace.steps if s.kind == "tool"][0]
        self.assertTrue(tool_step.detail["ok"])
        self.assertIn("continuation_probability", tool_step.detail["result"])

    def test_budget_must_be_given_one_way(self):
        """Seen with Gemma 3: an invented band next to the real amount, and 12 lakh sent as 12,000,000."""
        tools = sarp_registry()
        both = tools.run("predict_continuation", {**GOOD_ARGS, "budget_band": "16-20K"})
        self.assertFalse(both.ok)
        wrong_unit = tools.run("predict_continuation", {**GOOD_ARGS, "budget_amount": 12_000_000})
        self.assertFalse(wrong_unit.ok)
        band_only = {k: v for k, v in GOOD_ARGS.items() if not k.startswith("budget")} | {"budget_band": "10-15K"}
        self.assertTrue(tools.run("predict_continuation", band_only).ok)

    def test_null_optional_arguments_are_ignored(self):
        """Seen with Gemma 3: it sends "course": null for details the counsellor did not give."""
        result = sarp_registry().run("predict_continuation", {**GOOD_ARGS, "course": None, "institution": None})
        self.assertTrue(result.ok, result.error)

    def test_error_names_the_missing_fields(self):
        result = sarp_registry().run("predict_continuation", {k: v for k, v in GOOD_ARGS.items() if k != "intake"})
        self.assertIn("Missing: intake", result.error)

    def test_tool_input_error_reaches_the_model(self):
        def picky(x):
            raise ToolInputError("x must be even", allowed=[2, 4])
        tools = ToolRegistry([Tool("picky", "d", {"type": "object", "properties": {"x": {"type": "number"}}}, picky)])
        result = tools.run("picky", {"x": 3})
        self.assertEqual((result.ok, result.error, result.content), (False, "x must be even", {"allowed": [2, 4]}))


if __name__ == "__main__":
    unittest.main()
