"""CrewAI: one agent with our instructions as its backstory."""
from crewai import LLM, Agent
from crewai.mcp import MCPServerHTTP

from worker import MAX_CALLS, MODEL, MODEL_URL, SYSTEM, TOOLS_URL, serve


def run(message: str) -> str:
    agent = Agent(role="Assistant for study-abroad counsellors",
                  goal="Work out the student's case with the tools and tell the counsellor what to do next",
                  backstory=SYSTEM, mcps=[MCPServerHTTP(url=TOOLS_URL, streamable=True)], max_iter=MAX_CALLS,
                  llm=LLM(model=MODEL, custom_openai=True, base_url=f"{MODEL_URL}/v1", api_key="local"),
                  allow_delegation=False, memory=False, verbose=False)
    return agent.kickoff(message).raw


serve(run)
