"""Tests for the agent benchmark.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest agent.test_bench -v
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from agent.bench import task_sheet
from agent.bench.hub import Log, ShownRegistry, model_app, tool_app
from agent.harness.evaluate import EVAL_DATE

BLANK = dict.fromkeys(task_sheet.COLUMNS)


class TaskSheetTest(unittest.TestCase):
    def setUp(self):
        os.environ["SARP_TODAY"] = EVAL_DATE
        self.addCleanup(os.environ.pop, "SARP_TODAY", None)

    def row(self, **values):
        return {**BLANK, "id": "t", "language": "English", "written_by": "A", "checked_by": "B", **values}

    def test_new_sheet_has_36_empty_rows_and_is_never_overwritten(self):
        path = Path(tempfile.mkdtemp()) / "tasks.xlsx"
        task_sheet.make(path)
        rows = task_sheet.read(path)
        self.assertEqual(len(rows), 36)
        self.assertEqual(task_sheet.problems_in(rows[0]), ["no message yet"])
        with self.assertRaises(SystemExit):
            task_sheet.make(path)

    def test_good_prediction_row_passes_and_wrong_label_is_caught(self):
        good = self.row(set="prediction", message="CGPA 3.4 out of 4, UK, September 2027 intake, budget 15 lakh taka, "
                                                  "research level Yes Medium. Will she continue?",
                        gpa=3.4, gpa_scale="4", country="UK", budget_amount=15, budget_unit="lakh_taka",
                        due_diligence="Yes Medium", intake="2027-09")
        self.assertEqual(task_sheet.problems_in(good), [])
        self.assertTrue(task_sheet.problems_in(good | {"gpa": 3.9}))
        self.assertTrue(task_sheet.problems_in(good | {"budget_band": "10-15K"}))

    def test_verdict_that_disagrees_with_the_rules_is_reported(self):
        row = self.row(set="eligibility", verdict="Likely eligible",
                       message="My student wants Malaysia but the bank statement has not completed 28 days.")
        self.assertIn("decide together", task_sheet.problems_in(row)[0])
        self.assertEqual(task_sheet.problems_in(row | {"verdict": "Not yet eligible"}), [])

    def test_a_second_person_must_check(self):
        row = self.row(set="past_cases", message="Have we helped students like this before?", checked_by="A")
        self.assertEqual(task_sheet.problems_in(row), ["written and checked by the same person"])


class ToolServerTest(unittest.TestCase):
    def setUp(self):
        self.log = Log()
        self.client = TestClient(tool_app(self.log))

    def rpc(self, method, **params):
        return self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).json()["result"]

    def test_lists_the_same_five_tools_sarp_agent_uses(self):
        from agent.harness.sarp_tools import sarp_registry
        self.assertEqual(self.rpc("initialize", protocolVersion="2025-06-18")["protocolVersion"], "2025-06-18")
        tools = {t["name"]: t["inputSchema"] for t in self.rpc("tools/list")["tools"]}
        registry = ShownRegistry(list(sarp_registry().tools.values()))
        self.assertEqual(tools, {t["function"]["name"]: t["function"]["parameters"] for t in registry.native_specs()})
        self.assertEqual(len(tools), 5)
        self.assertNotIn("oneOf", tools["predict_continuation"])      # CrewAI cannot read it ...
        both = dict(gpa=3.5, country="UK", due_diligence="No", intake="2027-09", budget_band="10-15K", budget_amount=9)
        self.assertTrue(self.rpc("tools/call", name="predict_continuation", arguments=both)["isError"])   # ... still enforced
        self.assertEqual(self.client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}).status_code, 202)

    def test_calls_are_run_and_logged(self):
        good = self.rpc("tools/call", name="get_evidence", arguments={"factor": "budget"})
        bad = self.rpc("tools/call", name="get_evidence", arguments={"factor": "horoscope"})
        asked = self.rpc("tools/call", name="ask_counsellor", arguments={"questions": ["What is the GPA?"]})
        self.assertEqual((good["isError"], bad["isError"]), (False, True))
        self.assertIn("End your turn", asked["content"][0]["text"])
        self.assertEqual([(t["name"], t["ok"]) for t in self.log.finish()["tools"]],
                         [("get_evidence", True), ("get_evidence", False), ("ask_counsellor", True)])


class ModelProxyTest(unittest.TestCase):
    def setUp(self):
        self.sent, self.log = [], Log()

        def ollama(request):
            self.sent.append(json.loads(request.content))
            if request.url.path == "/api/chat":
                return httpx.Response(200, text='{"message":{"content":"a"}}\n{"done":true,"prompt_eval_count":7,"eval_count":2}\n')
            return httpx.Response(200, text='data: {"choices":[]}\n\ndata: {"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\ndata: [DONE]\n')

        self.client = TestClient(model_app(self.log, "http://ollama.test", httpx.MockTransport(ollama)))

    def test_everyone_gets_the_same_settings_and_is_logged(self):
        tools = [{"type": "function", "function": {"name": "check_eligibility"}}]
        self.client.post("/v1/chat/completions", json={"model": "qwen3.5:4b", "temperature": 1.5, "max_tokens": 9999,
                                                       "stream": True, "messages": [], "tools": tools})
        self.client.post("/api/chat", json={"model": "qwen3.5:4b", "messages": [], "options": {"temperature": 2, "num_ctx": 1}})
        v1, native = self.sent
        self.assertEqual((v1["temperature"], v1["max_tokens"], v1["reasoning_effort"]), (0.1, 1024, "none"))
        self.assertEqual((native["options"], native["think"]), ({"temperature": 0.1, "num_predict": 1024}, False))
        calls = self.log.finish()["llm"]
        self.assertEqual([(c["prompt_tokens"], c["completion_tokens"]) for c in calls], [(5, 3), (7, 2)])
        self.assertEqual(calls[0]["tools_offered"], ["check_eligibility"])

    def test_tools_are_withdrawn_after_seven_calls(self):
        for _ in range(8):
            self.client.post("/v1/chat/completions", json={"model": "m", "messages": [], "tools": [{"function": {"name": "x"}}]})
        self.assertEqual(["tools" in body for body in self.sent], [True] * 7 + [False])

    def test_only_chat_is_allowed(self):
        self.assertEqual(self.client.post("/api/pull", json={"model": "x"}).status_code, 404)


class OutsideScoringTest(unittest.TestCase):
    """An outside agent is scored from the logs, never from what it says it did."""

    def score(self, task_id, tools, answer):
        from agent.bench.run import as_result
        from agent.harness.evaluate import TASK_SETS, load_tasks, score_task
        task = next(t for t in load_tasks(TASK_SETS[:-1]) if t["id"] == task_id)
        log = {"tools": [{"name": n, "arguments": a, "ok": True, "error": None, "grounding_blocked": False, "result": r}
                         for n, a, r in tools]}
        return score_task(task, as_result(task["message"], answer, None, log, "m"))

    def test_asking_counts_only_if_the_agent_then_stops(self):
        ask = ("ask_counsellor", {"questions": ["What is the intake?"]}, {"asked": ["What is the intake?"]})
        guess = ("predict_continuation", {"gpa": 3.5, "country": "Australia", "due_diligence": "No", "intake": "2027-09"},
                 {"status": "ok", "continuation_probability": 0.4})
        self.assertTrue(self.score("miss-03", [ask], "")["success"])
        self.assertFalse(self.score("miss-03", [ask, guess], "The chance is 40%.")["success"])

    def test_claiming_a_verdict_without_the_tool_fails(self):
        self.assertFalse(self.score("elig-01", [], "She is not yet eligible.")["success"])

    def test_any_extra_tool_is_noticed(self):
        from agent.bench.run import foreign_tools
        log = {"llm": [{"tools_offered": ["mcp__sarp__check_eligibility", "final_answer", "terminal"]}]}
        self.assertEqual(foreign_tools(log), ["terminal"])


class StatisticsTest(unittest.TestCase):
    def test_known_values(self):
        from agent.bench.report import by_task, holm, mcnemar, wilson
        low, high = wilson(41, 54)
        self.assertAlmostEqual(low, 0.631, places=2)
        self.assertAlmostEqual(high, 0.853, places=2)
        a = {i: True for i in range(10)}
        self.assertEqual(mcnemar(a, {i: i >= 6 for i in range(10)}), (6, 0, 0.03125))
        self.assertEqual(holm({"x": 0.01, "y": 0.04}), {"x": 0.02, "y": 0.04})
        self.assertEqual(by_task([{"id": "t", "success": s} for s in (True, False, True)]), {"t": True})


if __name__ == "__main__":
    unittest.main()
