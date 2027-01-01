"""smolagents. ToolCallingAgent, not CodeAgent: CodeAgent would run code the model writes."""
import json
import urllib.request

from smolagents import AgentError, MCPClient, OpenAIModel, ToolCallingAgent

from worker import MAX_CALLS, MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve


def required_inputs() -> dict:
    """smolagents drops the schema's "required" list and then demands every input, so read it here."""
    ask = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
    request = urllib.request.Request(TOOLS_URL, ask, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return {t["name"]: t["inputSchema"]["required"] for t in json.load(reply)["result"]["tools"]}


REQUIRED = required_inputs()


def stop_after_asking(step, agent, asked: list) -> None:
    """ask_counsellor ends the turn. smolagents has no setting for that, so interrupt it after a successful call."""
    calls = getattr(step, "tool_calls", None) or []
    if any(c.name == "ask_counsellor" for c in calls) and not getattr(step, "error", None):
        asked.append(True)
        agent.interrupt()


def run(message: str) -> str:
    with MCPClient({"url": TOOLS_URL, "transport": "streamable-http"}, structured_output=False) as tools:
        for tool in tools:
            for name, spec in tool.inputs.items():
                if name not in REQUIRED[tool.name]:
                    spec["nullable"] = True
        model = OpenAIModel(MODEL, api_base=f"{MODEL_URL}/v1", api_key="local", client_kwargs={"max_retries": 0})
        asked = []
        agent = ToolCallingAgent(tools=tools, model=model, instructions=SYSTEM, max_steps=MAX_CALLS, verbosity_level=0,
                                 step_callbacks=[lambda step, agent: stop_after_asking(step, agent, asked)])
        try:
            return agent.run(message)
        except AgentError:
            if asked:
                return ""           # the questions, which the tool server logged, are the reply
            raise


serve(run)
