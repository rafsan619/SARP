# SARP-Agent: virtual senior counsellor

An AI assistant for the agency's counsellors, not for students, built on the SARP-Net continuation model.
A counsellor describes a student's situation in English, Banglish or Bengali, the way they would tell a
senior colleague. The assistant then:

- **reads the case**: destination, level, course, result, English test, budget, bank statement, intake,
  study gap, visa refusal and dependants;
- **finds problems**: for example a bank statement under 28 days, a long study gap, a previous refusal,
  low English, a funding gap or a missed intake. Each is marked as a blocker, a risk or a check;
- **assesses eligibility**: likely eligible, potentially eligible, not yet eligible, or need more
  information, with the reason and what is missing;
- **suggests next steps**: what to verify, which documents to request, what to ask the student, the
  possible pathways and what to tell the student;
- **shows similar past cases**: the 200+ real agency conversations, with what our counsellor advised;
- **scores continuation risk** with SARP-Net and explains the SHAP drivers with project evidence;
- **trains new counsellors**: training mode explains why each step matters.

It is an **agent**, not a chatbot: the language model does not write the answer from a prompt. It decides
which tools to use (the case rules, SARP-Net, past cases, the paper's evidence, or a question back to the
counsellor), the harness checks every tool call and runs it, and the answer is built from the tool results.
Requests outside study-abroad counselling ("Give me the program for Hello World"), document fraud and
attempts to change its instructions are refused by a guardrail before the model sees them. While it works,
the page shows each tool step; afterwards the steps fold away under the answer.

The counsellor makes the final decision. They can correct any detail on the case sheet, dismiss a
problem that doesn't apply, and flag a case for a senior counsellor. Senior counsellors see every case,
with the agent's tool steps for each reply, on the team overview page.

## Run it

1. Install the Python packages (Python 3.12, from the repository root):
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt -r agent/requirements.txt
   ```
2. Install [Ollama](https://ollama.com) and download the model: `ollama pull gemma3:4b`
3. Start the website from the repository root:
   ```
   .venv\Scripts\python.exe -m agent.server
   ```
   - Case assistant: http://127.0.0.1:8000
   - Team overview: http://127.0.0.1:8000/team

**Without an AI model the site still works.** If Ollama is off, or stops partway through a reply, the
assistant says that AI writing is offline. It then gives a structured answer built from the case rules
and past cases: the assessment, the problems, what to check, what to ask, the options and the next steps.
The follow-up buttons (documents, pathways, what to tell the student, what else to ask) also work offline.

To put the site online (Vercel, a free Neon database, the PC's GPU as the AI with a free hosted backup),
follow [DEPLOY.md](DEPLOY.md).

## How an answer is made

| Part | File | Source of truth |
|---|---|---|
| Reading the case from the counsellor's message | `extract.py`, `casebook.py` | Rules for English, Banglish and Bengali |
| Problems, eligibility, checks, next steps | `casebook.py` | Agency case rules: entry requirements, 28-day bank rule, gap, refusal and English thresholds |
| Similar past cases | `cases.py` | The agency's real counsellor conversations (problem type first, then wording) |
| Continuation risk and SHAP drivers | `risk_tool.py` | SARP-Net Gradient Boosting model, same code as the dashboard |
| Evidence for each driver | `findings.py` | `results_ablation/`, `experiments/results/e2_*`, `results_paper2/` |
| Input guardrail | `harness/guardrails.py` | Rules, plus a yes/no LLM judge for unclear messages. Refused messages never reach the agent |
| The answer | `chat.py` → `harness/web.py` → `harness/loop.py` | The agent: the model picks tools from `harness/sarp_tools.py`, the harness checks arguments and figures. Without a model, `chat.py` lays out the case rules and past cases instead |
| PC model gateway | `llm_gateway.py`, `start_gateway.ps1` | Lets the online site use the PC's GPU safely |
| Storage | `store.py` | SQLite at `../agent_data/sarp_agent.db` on the PC; Postgres when `DATABASE_URL` is set |

## Data

Past cases and counsellor examples come from `../data/splits/train.jsonl` and `val.jsonl`, made by
`data_prep/parse_conversations.py`. They're kept outside the repository because the conversations are
confidential. Online, `python -m agent.seed_examples` uploads them to the database. The test split is
never used, so it stays clean for evaluation.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SARP_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | AI endpoint (OpenAI-compatible) |
| `SARP_LLM_API_KEY` | empty | Key for that endpoint (the gateway key online) |
| `SARP_LLM_MODEL` | `gemma3:4b` | Model name; set to the fine-tuned model's name once imported |
| `SARP_LLM_FALLBACK_*` | not set | Optional backup AI (base URL, key, model) |
| `DATABASE_URL` | not set | Postgres connection; without it cases go to SQLite |
| `SARP_COUNSELLOR_PIN` | not set | PIN for the whole app. Required online; optional on the PC |
| `SARP_POLITICAL_PHASE` | `Newly Elected` | Phase used for every prediction |
| `SARP_BDT_PER_USD` | `122` | Exchange rate for budgets given in taka |
| `SARP_DATA_DIR` | `../data` | Folder holding `splits/` for past cases |
| `SARP_DB_PATH` | `../agent_data/sarp_agent.db` | Case database |

## The agent harness

`agent/harness/` is the tool-calling agent behind the website (see the plan doc "SARP-Agent: From
Chatbot to Real Agent"). The LLM decides which tool to call; the harness checks and runs it, feeds the
result back and repeats, up to a step limit. On the PC every run is saved as a JSON trace in
`../agent_data/traces/` (not online: Vercel has no lasting disk, so there the steps are kept with each
reply in the database instead).

For each counsellor message the website (`chat.py`):
1. runs the input guardrail; a refused message gets a fixed reply and a badge, and the case is not changed;
2. updates the case sheet from the message, so the counsellor sees what was understood;
3. runs the agent (`harness/web.py`) on the first reachable model (team PC, then the backup), streaming
   each tool step to the page. Details the counsellor typed into the case sheet are passed to the agent
   too, so the argument guardrail accepts them as the counsellor's;
4. falls back to the case-rules answer, with a notice, if no model is reachable or the model fails to give
   a usable answer.

| File | Role |
|---|---|
| `harness/llm_client.py` | Any OpenAI-compatible model. Native tool calling, or prompted JSON tool calling for models without it (Gemma 3 in Ollama); `auto` picks the right one |
| `harness/tools.py` | Tool registry: schema validation, clear errors back to the model |
| `harness/sarp_tools.py` | The tools: `predict_continuation` (SARP-Net), `check_eligibility` (case rules), `search_past_cases`, `get_evidence` (paper findings), `ask_counsellor` |
| `harness/guardrails.py` | Input guard (off-topic, misuse, prompt injection, refused before the LLM), argument grounding (tool values must come from the counsellor), output grounding (figures must come from tool results) |
| `harness/loop.py` | The agent loop and system prompt |
| `harness/trace.py` | Run traces with the counts the evaluation needs; a listener shows steps live |
| `harness/web.py` | Runs the agent for the website: model endpoints, language and training-mode lines, step events |
| `harness/compare.py` | Builds `results_agent/COMPARISON.md`: every model and setting side by side |

Try it (Ollama running). Without a message it runs the acceptance tests, including "Give me the program
for Hello World", which is refused:
```
.venv\Scripts\python.exe -m agent.harness.demo
.venv\Scripts\python.exe -m agent.harness.demo --model <another model> "My student ..."
.venv\Scripts\python.exe -m agent.harness.demo --no-guardrails "..."     (bare agent, for comparison)
```

### Evaluating the agent

`agent/harness/evaluate.py` runs the same tests and metrics for any model in the harness:

| Test set | Where | What it checks |
|---|---|---|
| Counselling tasks (23, hand-labelled) | `agent/eval/counselling_tasks.json` | Right tools, correct SARP-Net arguments, verdicts, asking when details are missing |
| Guardrail prompts (74) | `agent/eval/guardrail_prompts.json` | Off-topic, misuse and injection refused; genuine counselling messages not refused |
| Held-out tasks (30) | built privately from the test conversations into `../agent_data/eval/` | Real cases handled with tools and no unsupported figures |

```
.venv\Scripts\python.exe -m agent.harness.evaluate --build-heldout
.venv\Scripts\python.exe -m agent.harness.evaluate --guard-only --no-judge
.venv\Scripts\python.exe -m agent.harness.evaluate --model gemma3:4b
```
Summaries with aggregate metrics only go to `results_agent/`; per-case results and traces stay in
`../agent_data/eval/runs/`. `--no-guardrails` measures the bare agent, and
`python -m agent.harness.compare` rebuilds the comparison table.

### Known limits (Gemma 3 4B on the team PC)

- It sometimes stops after one tool, e.g. checks eligibility but does not also score continuation when
  asked "what is his chance to continue". That is the model's choice; the comparison table measures it.
- It often answers in English even when the counsellor writes Banglish or Bengali.
- A reply takes about 10–25 s, because each tool step is another model call.

## Tests

```
.venv\Scripts\python.exe -m unittest agent.test_risk_tool agent.test_chat agent.test_deploy agent.test_harness -v
```
Set `TEST_DATABASE_URL` to a Postgres database to also run the storage tests against Postgres.
