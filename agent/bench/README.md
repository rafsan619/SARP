# Agent benchmark

Compares SARP-Agent with other agents on the same model, the same five SARP tools, the same tasks and one scorer.

| Agent | Adapter | Version |
|---|---|---|
| SARP-Agent, SARP-Agent without guardrails, plain model without tools | built in (`run.py`) | this repository |
| LangGraph (LangChain `create_agent`) | `adapters/langgraph_agent.py` | langchain 1.7.1, langgraph 1.3.6 |
| CrewAI | `adapters/crewai_agent.py` | 1.15.56 |
| OpenAI Agents SDK | `adapters/openai_agents_agent.py` | 0.30.0 |
| smolagents (`ToolCallingAgent`) | `adapters/smolagents_agent.py` | 1.26.2 |
| Hermes Agent | `adapters/hermes_agent.py` | v2026.9.24 |
| OpenClaw | `adapters/openclaw_agent.py` | 2026.12.26 |

## How it works

    run.py -> agent in its own process -> model proxy (11500) -> Ollama (11600)
                     |
                     +-> SARP tool server over MCP (8765)

- `hub.py` runs the tool server and the proxy. They log every tool call and model call, and agents are scored from
  that log, not from their own reports.
- The proxy gives everyone the same temperature, reply limit (1,024 tokens) and thinking mode.
- Every agent may make 7 model calls per task (SARP-Agent: 6 steps and a final answer; its guardrail may add one).
- After `ask_counsellor`, outside agents are told to end their turn with what they have found so far. None is cut
  off, because SARP-Agent's own reply also states the verdict it already knows.
- An agent that is offered any tool besides the five SARP tools is stopped.

## Set up

Each agent is installed in `../bench_envs/<name>`, outside the repository:

```powershell
uv venv ..\bench_envs\langgraph --python 3.12
uv pip install --python ..\bench_envs\langgraph\Scripts\python.exe "langchain[mcp]==1.7.1" "langgraph==1.3.6" langchain-openai
uv venv ..\bench_envs\crewai --python 3.12
uv pip install --python ..\bench_envs\crewai\Scripts\python.exe "crewai[litellm]==1.15.56"
uv venv ..\bench_envs\openai_agents --python 3.12
uv pip install --python ..\bench_envs\openai_agents\Scripts\python.exe "openai-agents==0.30.0"
uv venv ..\bench_envs\smolagents --python 3.12
uv pip install --python ..\bench_envs\smolagents\Scripts\python.exe "smolagents[mcp,openai]==1.26.2"
git clone --depth 1 --branch v2026.9.24 https://github.com/NousResearch/hermes-agent.git ..\bench_envs\hermes_src
uv venv ..\bench_envs\hermes --python 3.12
uv pip install --python ..\bench_envs\hermes\Scripts\python.exe -e "..\bench_envs\hermes_src[mcp]"
npm install --prefix ..\bench_envs\openclaw openclaw@2026.12.26 --ignore-scripts
```

The benchmark uses its own Ollama server, so the website's server keeps its settings. Hermes needs a 64K context;
the smaller cache format makes that fit on the 6 GB GPU:

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11600"; $env:OLLAMA_CONTEXT_LENGTH = "65536"; $env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q4_0"; $env:OLLAMA_NUM_PARALLEL = "1"; ollama serve
```

## Run

```powershell
.venv\Scripts\python.exe -m agent.bench.run --model qwen3.5:4b --tasks smoke --name smoke      # 5 tasks each
.venv\Scripts\python.exe -m agent.bench.run --model qwen3.5:4b --tasks all --guard --name final # everything
.venv\Scripts\python.exe -m agent.bench.report final
```

A stopped run continues when started again with the same `--name`. Answers are saved in `../agent_data/bench/`,
which is private because it contains case text; the report in `results_agent/` contains only totals.

New tasks come from the team's Excel sheet: see `task_sheet.py`.

## Changes made before the new tasks were written

Recorded because SARP-Agent should not be tuned once the new tasks exist.

- **Eligibility rules (shared by every agent with tools):** "has completed 28 days" and "bank statement ready" now
  count as ready, "only 10 days old" as not ready, and "no study gap", "no visa refusal" or "no dependants" no longer
  count as problems. "Singapore" no longer reads as a study gap. On the 24 old tasks only elig-08 changes:
  Potentially eligible -> Likely eligible.
- **SARP-Agent only:** its argument check accepts the Bengali spelling "রিসার্চ" for research.
