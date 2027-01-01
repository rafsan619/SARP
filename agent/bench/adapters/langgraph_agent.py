"""LangGraph, through LangChain's create_agent."""
import asyncio

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI

from worker import MAX_CALLS, MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve


async def run(message: str) -> str:
    async with MCPAdapter(TOOLS_URL) as adapter:
        tools = await adapter.list_tools()
        for tool in tools:
            tool.return_direct = tool.name == "ask_counsellor"      # asking ends the turn
        agent = create_agent(ChatOpenAI(model=MODEL, base_url=f"{MODEL_URL}/v1", api_key="local", max_retries=0),
                             tools, system_prompt=SYSTEM)
        result = await agent.ainvoke({"messages": [{"role": "user", "content": message}]},
                                     {"recursion_limit": 2 * MAX_CALLS + 1})
        return result["messages"][-1].text


serve(lambda message: asyncio.run(run(message)))
