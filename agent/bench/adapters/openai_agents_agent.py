"""OpenAI Agents SDK with the local model."""
import asyncio

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from agents.agent import StopAtTools
from agents.mcp import MCPServerStreamableHttp

from worker import MAX_CALLS, MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve

set_tracing_disabled(True)


async def run(message: str) -> str:
    client = AsyncOpenAI(base_url=f"{MODEL_URL}/v1", api_key="local", max_retries=0, timeout=600)
    async with MCPServerStreamableHttp({"url": TOOLS_URL}, name="sarp", client_session_timeout_seconds=60) as server:
        agent = Agent(name="SARP", instructions=SYSTEM, mcp_servers=[server],
                      model=OpenAIChatCompletionsModel(model=MODEL, openai_client=client),
                      tool_use_behavior=StopAtTools(stop_at_tool_names=["ask_counsellor"]))
        return (await Runner.run(agent, message, max_turns=MAX_CALLS)).final_output


serve(lambda message: asyncio.run(run(message)))
