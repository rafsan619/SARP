"""SARP-Agent on the website: the chat engine hands each counsellor message to the guarded agent.

    AgentService.check_input   the input guardrail (rules, plus the LLM judge when a model is reachable)
    AgentService.run           the agent loop on the first reachable model endpoint (team PC, then backup)
    step_event                 turns the agent's steps into small events the page shows while it works

The agent, its tools and its guardrails are the same code the evaluation measured (agent/harness/); only
the language and training-mode lines are added to its instructions here.
"""
from __future__ import annotations

import os

import httpx

from agent.harness.guardrails import ArgumentGrounder, GuardDecision, InputGuard, OutputGrounder, llm_judge
from agent.harness.llm_client import LLMError, ToolLLM
from agent.harness.loop import SYSTEM_PROMPT, Agent, AgentResult
from agent.harness.sarp_tools import sarp_registry, use_shared

TOOL_LABELS = {
    "check_eligibility": "Checking the agency's eligibility rules",
    "predict_continuation": "Scoring continuation with SARP-Net",
    "search_past_cases": "Searching similar past cases",
    "get_evidence": "Looking up the project's evidence",
    "ask_counsellor": "Asking you for the missing details",
    "output_check": "Checking every figure in the answer",
}
TRAINING_LINE = ("\n\nTraining mode: the counsellor is new and may ask about a TYPE of case rather than one student. "
                 "Use check_eligibility with their description and search_past_cases, then explain the reasoning "
                 "step by step so they learn. Only ask for details if they are describing a real student.")
LANGUAGE_LINE = "\n\nWrite the final answer in {language}."
FOLLOW_UP_LINE = ("\n\nThis is a follow-up: you already answered this case above. Answer only the counsellor's new "
                  "question (use tools again for any facts you need) and do not repeat your earlier answer.")


class AgentUnavailable(RuntimeError):
    """No model endpoint could run the agent; the chat engine falls back to the case rules.
    `reachable` is True when a model answered but failed (an error reply), rather than being down."""

    def __init__(self, message: str, reachable: bool = False):
        super().__init__(message)
        self.reachable = reachable


class AgentService:
    def __init__(self, router, risk=None, library=None, timeout: float = 60.0, time_budget_s: float = 75.0):
        self.router = router              # agent.llm.LLMRouter: which endpoints exist and which are up
        self.timeout = timeout            # one model call
        self.time_budget_s = time_budget_s  # whole run: Vercel stops a request at 120 s (vercel.json)
        use_shared(risk, library)         # tools use the website's SARP-Net and past cases (loaded once)
        self.tools = sarp_registry()
        self._clients: dict[tuple, ToolLLM] = {}
        self.save_traces = not os.environ.get("VERCEL") and os.environ.get("SARP_SAVE_TRACES", "1") != "0"

    def client(self, endpoint) -> ToolLLM:
        """One tool-calling client per endpoint, kept so it remembers prompted mode once it switches."""
        key = (endpoint.base_url, endpoint.model)
        if key not in self._clients:
            self._clients[key] = ToolLLM(endpoint.base_url, endpoint.model, endpoint.api_key,
                                         timeout=self.timeout, transport=endpoint.transport)
        return self._clients[key]

    def check_input(self, text: str, in_conversation: bool) -> GuardDecision:
        live = [e for e in self.router.endpoints if e.available()]
        judge = llm_judge(self.client(live[0])) if live else None
        return InputGuard(judge).check(text, in_conversation=in_conversation)

    def run(self, message: str, history: list[dict], language: str, training: bool, listener=None) -> AgentResult:
        follow_up = any(m["role"] == "assistant" for m in history)
        prompt = (SYSTEM_PROMPT + (TRAINING_LINE if training else "") + (FOLLOW_UP_LINE if follow_up else "")
                  + LANGUAGE_LINE.format(language=language))
        problems, reachable = [], False
        for endpoint in self.router.endpoints:
            if not endpoint.available():
                continue
            if problems and listener:
                listener("restart", {"endpoint": endpoint.name})
            agent = Agent(self.client(endpoint), self.tools, system_prompt=prompt, grounder=ArgumentGrounder(),
                          output_grounder=OutputGrounder(), save_traces=self.save_traces,
                          time_budget_s=self.time_budget_s)
            try:
                result = agent.run(message, history, listener=listener)
            except (LLMError, httpx.HTTPError) as error:
                # Only a connection problem or an outage status means the endpoint is down; an error reply
                # about this request (HTTP 400/500 from the model) does not.
                down = isinstance(error, httpx.HTTPError) or error.status in (401, 403, 404, 502, 503, 504)
                if down:
                    endpoint.mark_down(f"agent call failed ({type(error).__name__})")
                reachable = reachable or not down
                problems.append(f"{endpoint.name}: {type(error).__name__}: {error}"[:200])
                continue
            self.router.last_used = endpoint.name
            return result
        raise AgentUnavailable("; ".join(problems) or "no model endpoint reachable", reachable=reachable)


# ---------------------------------------------------------------------- what the page shows
def _result_note(name: str, result: dict) -> str:
    if name == "check_eligibility":
        n = len(result.get("problems", []))
        return f"{result.get('verdict')}" + (f", {n} problem{'s' if n != 1 else ''} found" if n else "")
    if name == "predict_continuation":
        if result.get("status") == "ok":
            return f"{result['continuation_probability']:.0%} chance to continue ({result['risk_tier']})"
        return "Needs " + ", ".join(result.get("missing", []))
    if name == "search_past_cases":
        n = len(result.get("cases", []))
        return f"{n} similar past case{'s' if n != 1 else ''}"
    if name == "get_evidence":
        return f"Evidence for {result.get('factor', '').replace('_', ' ')}"
    if name == "ask_counsellor":
        return f"{len(result.get('asked', []))} question(s) for you"
    return "Done"


def step_event(kind: str, detail: dict) -> dict | None:
    """One agent step as a page event, or None for steps the counsellor does not need to see."""
    if kind == "tool_start":
        name = detail.get("name", "")
        return {"type": "step", "phase": "start", "tool": name, "label": TOOL_LABELS.get(name, name)}
    if kind == "tool":
        name = detail.get("name", "")
        if detail.get("grounding_blocked"):
            ok, note = False, "Blocked by a guardrail: a value was not in your message, so the agent must fix or ask"
        elif not detail.get("ok"):
            ok, note = False, "The tool rejected the input; the agent will correct it"
        else:
            ok, note = True, _result_note(name, detail.get("result") or {})
        return {"type": "step", "phase": "end", "tool": name, "label": TOOL_LABELS.get(name, name), "ok": ok,
                "note": note}
    if kind == "guard" and detail.get("stage") == "output" and detail.get("ungrounded"):
        return {"type": "step", "phase": "end", "tool": "output_check", "label": TOOL_LABELS["output_check"],
                "ok": False, "note": "Figures no tool supported were sent back for correction: "
                                     + ", ".join(detail["ungrounded"][:4])}
    if kind == "restart":
        return {"type": "step", "phase": "restart"}
    return None
