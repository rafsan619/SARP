"""SARP-Agent harness: the code that turns an LLM into an agent.

The LLM only produces text. The harness gives it a role and a set of tools, runs the tool calls the model
chooses, feeds the results back, stops the loop, and records every step:

    llm_client.py  talks to any OpenAI-compatible model, with native or prompted tool calling
    tools.py       tool registry: name, description, JSON schema, validation, execution
    sarp_tools.py  the project's tools (SARP-Net continuation prediction, ...)
    loop.py        the agent loop: think, act, observe, repeat until an answer or the step limit
    trace.py       one JSON trace per run, used for the evaluation metrics
    demo.py        try it from the command line

See the plan doc "SARP-Agent: From Chatbot to Real Agent" for the design.
"""
from agent.harness.loop import Agent, AgentResult
from agent.harness.tools import Tool, ToolRegistry

__all__ = ["Agent", "AgentResult", "Tool", "ToolRegistry"]
