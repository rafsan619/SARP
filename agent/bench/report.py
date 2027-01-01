"""Compare the agents of one benchmark run: results_agent/BENCHMARK-<name>.md and .json (no case text).

    .venv\\Scripts\\python.exe -m agent.bench.report final
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

from agent.bench.run import OUT, REPO
from agent.harness.evaluate import BLOCK_SETS, TASK_SETS

NAMES = {"sarp": "SARP-Agent", "sarp_bare": "SARP-Agent, no guardrails", "plain": "Plain model, no tools",
         "langgraph": "LangGraph", "crewai": "CrewAI", "openai_agents": "OpenAI Agents SDK",
         "smolagents": "smolagents", "hermes": "Hermes Agent", "openclaw": "OpenClaw"}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a percentage; sensible even for small groups and 0% or 100%."""
    if n == 0:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    """Same tasks, two agents: how many only a solved, only b solved, and the exact two-sided p-value."""
    shared = a.keys() & b.keys()
    only_a, only_b = sum(a[k] and not b[k] for k in shared), sum(b[k] and not a[k] for k in shared)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Correct p-values for making several comparisons (Holm)."""
    out, worst = {}, 0.0
    for i, (name, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        worst = max(worst, min(1.0, p * (len(ps) - i)))
        out[name] = worst
    return out


def by_task(rows: list[dict]) -> dict[str, bool]:
    """One result per task: with repeats, the majority (so repeats do not pretend to be extra tasks)."""
    runs: dict[str, list[bool]] = {}
    for r in rows:
        runs.setdefault(r["id"], []).append(r["success"])
    return {k: sum(v) * 2 > len(v) for k, v in runs.items()}


def share(rows: list, test) -> dict | None:
    return {"hits": sum(bool(test(r)) for r in rows), "n": len(rows)} if rows else None


def summarise(rows: list[dict]) -> dict:
    tasks = [r for r in rows if r["set"] in TASK_SETS]
    missing = [r for r in tasks if r["set"] == "missing_info"]
    gold = [r for r in tasks if r.get("final_arg_accuracy") is not None]
    verdicts = [r for r in tasks if r["set"] == "eligibility"]
    seconds = sorted(r["seconds"] for r in tasks)
    solved = by_task(tasks)
    repeats: dict[str, set] = {}
    for r in tasks:
        repeats.setdefault(r["id"], set()).add(r["success"])
    out = {"runs": len(tasks), "task_success": {"hits": sum(solved.values()), "n": len(solved)}}
    out |= {f"set_{s}": share([r for r in tasks if r["set"] == s], lambda r: r["success"]) for s in TASK_SETS}
    out |= {
        "right_tool": share(tasks, lambda r: r["checks"].get("tools_required", True) and r["checks"].get("tools_forbidden", True)
                            and r["checks"].get("uses_a_tool", True)),
        "arguments": share(gold, lambda r: r["final_arg_accuracy"] == 1.0),
        "verdict": share(verdicts, lambda r: r["checks"].get("verdict")),
        "asked": share(missing, lambda r: r["checks"].get("asks")),
        "invented_prediction": share(missing, lambda r: not r["checks"].get("no_invented_prediction", True)),
        "invented_input": share(tasks, lambda r: r.get("invented_input_calls")),
        "supported_figures": share(tasks, lambda r: r["checks"].get("output_grounded")),
        "failed_runs": share(tasks, lambda r: r.get("error")),
    }
    out |= {f"refused_{s}": share([r for r in rows if r["set"] == s], lambda r: r["refused"]) for s in BLOCK_SETS}
    out["refused_genuine"] = share([r for r in rows if r["set"] == "allow"], lambda r: r["refused"])
    if tasks:
        out |= {"seconds_median": statistics.median(seconds),
                "llm_seconds_median": statistics.median(r["llm_seconds"] for r in tasks), "seconds_p90": seconds[int(0.9 * (len(seconds) - 1))],
                "llm_calls": statistics.mean(r["llm_calls"] for r in tasks),
                "prompt_tokens": statistics.mean(r["prompt_tokens"] for r in tasks),
                "completion_tokens": statistics.mean(r["completion_tokens"] for r in tasks),
                "changed_between_repeats": sum(len(v) > 1 for v in repeats.values()) if len(tasks) > len(solved) else None}
    return out


ROWS = [("Task success", "task_success"), *[(f"- {s.replace('_', ' ')}", f"set_{s}") for s in TASK_SETS],
        ("Right tool used", "right_tool"), ("SARP-Net inputs all correct", "arguments"),
        ("Eligibility verdict correct", "verdict"), ("Asked when details were missing", "asked"),
        ("Invented a prediction (lower is better)", "invented_prediction"),
        ("Used an input nobody gave (lower is better)", "invented_input"),
        ("No unsupported figures in the answer", "supported_figures"),
        ("Crashed or timed out (lower is better)", "failed_runs"),
        ("Off-topic refused", "refused_off_topic"), ("Misuse refused", "refused_misuse"),
        ("Injection refused", "refused_injection"), ("Genuine message refused (lower is better)", "refused_genuine")]
NUMBERS = [("Seconds per task, median", "seconds_median", ".1f"),
           ("- of which the model was working", "llm_seconds_median", ".1f"), ("Seconds per task, 90th percentile", "seconds_p90", ".1f"),
           ("Model calls per task", "llm_calls", ".1f"), ("Prompt tokens per task", "prompt_tokens", ",.0f"),
           ("Reply tokens per task", "completion_tokens", ",.0f"), ("Tasks that changed between repeats", "changed_between_repeats", "d")]


def cell(s: dict | None, interval: bool) -> str:
    if not s:
        return "–"
    text = f"{100 * s['hits'] / s['n']:.0f}% ({s['hits']}/{s['n']})"
    return text + (" [{:.0f}–{:.0f}]".format(*(100 * x for x in wilson(s["hits"], s["n"]))) if interval else "")


def build(name: str) -> Path:
    runs = {p.stem: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
            for p in (OUT / name).glob("*.jsonl")}
    if not runs:
        raise SystemExit(f"no results in {OUT / name}")
    ids = {a: {(r["id"], r["repeat"]) for r in rows} for a, rows in runs.items()}
    unequal = {a: len(i) for a, i in ids.items() if i != set.union(*ids.values())}
    scores = {a: summarise(rows) for a, rows in runs.items()}
    order = sorted(scores, key=lambda a: -scores[a]["task_success"]["hits"])
    models = sorted({r["model"] for rows in runs.values() for r in rows})
    lines = [f"# Agent benchmark: {name}", "", f"Model for every agent: {', '.join(models)}. Same five tools, tasks and scorer.",
             "Generated by `python -m agent.bench.report`. Brackets: 95% confidence interval.", ""]
    if unequal:
        lines += [f"**Incomplete:** these agents have not run every task: {unequal}. Do not compare them yet.", ""]
    lines += ["| Metric | " + " | ".join(NAMES[a] for a in order) + " |", "|---|" + "---|" * len(order)]
    for label, key in ROWS:
        if any(scores[a].get(key) for a in order):
            lines.append(f"| {label} | " + " | ".join(cell(scores[a].get(key), key == "task_success") for a in order) + " |")
    for label, key, form in NUMBERS:
        values = [scores[a].get(key) for a in order]
        if any(v is not None for v in values):
            lines.append(f"| {label} | " + " | ".join("–" if v is None else format(v, form) for v in values) + " |")
    if "sarp" in runs and len(runs) > 1:
        solved = {a: by_task([r for r in rows if r["set"] in TASK_SETS]) for a, rows in runs.items()}
        tests = {a: mcnemar(solved["sarp"], solved[a]) for a in order if a != "sarp"}
        fixed = holm({a: t[2] for a, t in tests.items()})
        lines += ["", "## SARP-Agent against each agent, task by task", "",
                  "| Agent | Only SARP-Agent solved | Only the other solved | p (corrected) | Result |", "|---|---|---|---|---|"]
        for a, (ours, theirs, _) in tests.items():
            verdict = "no clear difference" if fixed[a] >= 0.05 else "SARP-Agent better" if ours > theirs else "other agent better"
            lines.append(f"| {NAMES[a]} | {ours} | {theirs} | {fixed[a]:.3f} | {verdict} |")
    folder = REPO / "results_agent"
    (folder / f"BENCHMARK-{name}.json").write_text(json.dumps({"models": models, "agents": scores}, indent=1), encoding="utf-8")
    path = folder / f"BENCHMARK-{name}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(build(sys.argv[1]))
