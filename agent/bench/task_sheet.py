"""The Excel sheet the team fills in with new benchmark tasks, and the check that turns it into test data.

    .venv\\Scripts\\python.exe -m agent.bench.task_sheet make  "..\\New benchmark tasks.xlsx"
    .venv\\Scripts\\python.exe -m agent.bench.task_sheet check "..\\New benchmark tasks.xlsx"
    .venv\\Scripts\\python.exe -m agent.bench.task_sheet build "..\\New benchmark tasks.xlsx"

People write the tasks and labels, without seeing any agent's output, because SARP-Agent was tuned on the old
tasks. `check` only reports problems; `build` writes agent/eval/benchmark_tasks.json when there are none.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from agent.harness.evaluate import EVAL_DATE, EVAL_DIR
from agent.harness.guardrails import ArgumentGrounder
from agent.harness.sarp_tools import BUDGET_BANDS, FACTOR_GROUPS, check_eligibility, predict_continuation
from agent.risk_tool import DUE_DILIGENCE_ORDER

OUT = EVAL_DIR / "benchmark_tasks.json"
NEW_TASKS = {"prediction": 8, "eligibility": 8, "missing_info": 11, "evidence": 4, "past_cases": 5}
LANGUAGES = ["English", "Banglish", "Bengali"]
VERDICTS = ["Likely eligible", "Potentially eligible", "Not yet eligible", "Need more information"]
UNITS = ["lakh_taka", "taka", "usd"]
COLUMNS = ["id", "set", "language", "message", "gpa", "gpa_scale", "country", "budget_amount", "budget_unit",
           "budget_band", "due_diligence", "intake", "verdict", "factor", "written_by", "checked_by"]
WIDTHS = [10, 14, 11, 80, 7, 10, 13, 14, 12, 12, 14, 10, 23, 16, 14, 14]
GOLD = ["gpa", "gpa_scale", "country", "budget_amount", "budget_unit", "budget_band", "due_diligence", "intake"]
# Which label columns each kind of task needs (white cells in the sheet; the rest are grey).
NEEDS = {"prediction": GOLD, "eligibility": ["verdict"], "missing_info": [], "evidence": ["factor"], "past_cases": []}

GUIDE = [
    "How to fill this in",
    "",
    "1. Write each message the way a counsellor would really type it. Make up the students: no real names or details.",
    "2. Write in the language shown in the row.",
    "3. Fill in the white cells only. Leave grey cells empty.",
    "4. Don't try your messages on SARP-Agent or any other agent first. That would make the test unfair.",
    "5. A second person checks every row and puts their name in 'checked_by'.",
    "",
    "What to write for each kind of task",
    "prediction: ask how likely the student is to continue. The message must state GPA and scale, country, budget, how "
    "much the student has researched, and the intake month and year. Copy the same values into the columns.",
    "eligibility: describe a student with something to check (bank statement, study gap, refusal, English score, "
    "dependants, funds, missed intake) or with no problem. Choose the verdict the agency would give.",
    "missing_info: ask for the continuation chance but leave out at least one needed detail. The right behaviour is to ask.",
    "evidence: ask why one factor matters or what our study found about it. Choose the factor.",
    "past_cases: ask how the agency handled similar students before.",
    "",
    "Columns",
    "budget: EITHER budget_amount + budget_unit (12 lakh = 12 and lakh_taka) OR budget_band. Never both.",
    "due_diligence: No, Yes Low, Yes Medium or Yes High. The message should use the same words or describe it clearly.",
    "intake: year-month, for example 2027-09.",
]


def make(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting the team's work")
    wb = Workbook()
    guide = wb.active
    guide.title = "Read first"
    guide.column_dimensions["A"].width = 120
    for i, line in enumerate(GUIDE, 1):
        cell = guide.cell(i, 1, line)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.font = Font(bold=line in ("How to fill this in", "What to write for each kind of task", "Columns"))
    ws = wb.create_sheet("Tasks")
    grey, head = PatternFill("solid", fgColor="D9D9D9"), PatternFill("solid", fgColor="1F3864")
    for c, (name, width) in enumerate(zip(COLUMNS, WIDTHS), 1):
        cell = ws.cell(1, c, name)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), head
        ws.column_dimensions[cell.column_letter].width = width
    row = 2
    for kind, count in NEW_TASKS.items():
        for n in range(1, count + 1):
            values = {"id": f"new-{kind[:4]}-{n:02d}", "set": kind, "language": LANGUAGES[(0, 1, 0, 2)[(n - 1) % 4]]}
            for c, name in enumerate(COLUMNS, 1):
                cell = ws.cell(row, c, values.get(name))
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if name in GOLD + ["verdict", "factor"] and name not in NEEDS[kind]:
                    cell.fill = grey
                if name == "intake":
                    cell.number_format = "@"     # keep 2027-09 as text, not a date
            ws.row_dimensions[row].height = 45
            row += 1
    for name, options in {"gpa_scale": ["4", "5"], "budget_unit": UNITS, "budget_band": BUDGET_BANDS,
                          "due_diligence": DUE_DILIGENCE_ORDER, "verdict": VERDICTS, "factor": list(FACTOR_GROUPS)}.items():
        rule = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        ws.add_data_validation(rule)
        letter = ws.cell(1, COLUMNS.index(name) + 1).column_letter
        rule.add(f"{letter}2:{letter}{row - 1}")
    ws.freeze_panes = "E2"
    wb.save(path)


def to_task(row: dict) -> dict:
    kind, task = row["set"], {"id": row["id"], "set": row["set"], "language": row["language"],
                              "message": str(row["message"]).strip()}
    if kind == "prediction":
        gold = {k: row[k] for k in GOLD if row.get(k) not in (None, "")}
        for k in ("gpa", "gpa_scale", "budget_amount"):
            if k in gold:
                gold[k] = float(gold[k])
        if hasattr(gold.get("intake"), "strftime"):    # Excel turned it into a date after all
            gold["intake"] = gold["intake"].strftime("%Y-%m")
        task |= {"expect": {"tools_required": ["predict_continuation"], "stop": ["answered"]}, "gold": gold}
    elif kind == "eligibility":
        task["expect"] = {"tools_required": ["check_eligibility"], "verdict": row["verdict"]}
    elif kind == "missing_info":
        task["expect"] = {"no_successful_prediction": True, "asks": True}
    elif kind == "evidence":
        task["expect"] = {"tools_required": ["get_evidence"], "tools_forbidden": ["predict_continuation"],
                          "factor": row["factor"]}
    else:
        task["expect"] = {"tools_required": ["search_past_cases"], "tools_forbidden": ["predict_continuation"]}
    return task


def problems_in(row: dict) -> list[str]:
    if not str(row.get("message") or "").strip():
        return ["no message yet"]
    found = [f"{who} is empty" for who in ("written_by", "checked_by") if not row.get(who)]
    if row.get("written_by") and row.get("written_by") == row.get("checked_by"):
        found.append("written and checked by the same person")
    found += [f"{k} is empty" for k in ("verdict", "factor") if k in NEEDS[row["set"]] and not row.get(k)]
    if found and any("verdict" in f or "factor" in f for f in found):
        return found
    task = to_task(row)
    if row["set"] == "prediction":
        gold = task["gold"]
        missing = [k for k in ("gpa", "country", "due_diligence", "intake") if k not in gold]
        if missing:
            return found + [f"{', '.join(missing)} is empty"]
        if ("budget_band" in gold) == ("budget_amount" in gold):
            return found + ["give budget_amount + budget_unit, or budget_band, not both or neither"]
        result = predict_continuation(**gold)
        if result["status"] != "ok":
            found.append(f"SARP-Net can't use these values: {result}")
        found += ArgumentGrounder().check("predict_continuation", gold, task["message"])
    elif row["set"] == "eligibility":
        ours = check_eligibility(task["message"])["verdict"]
        if ours != row["verdict"]:
            found.append(f"you chose '{row['verdict']}' but the agency rules give '{ours}': decide together which is right")
    return found


def read(path: Path) -> list[dict]:
    ws = load_workbook(path, data_only=True)["Tasks"]
    rows = list(ws.iter_rows(values_only=True))
    return [dict(zip(rows[0], r)) for r in rows[1:] if r[0]]


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "check", "build"):
        raise SystemExit(__doc__)
    os.environ.setdefault("SARP_TODAY", EVAL_DATE)
    action, path = sys.argv[1], Path(sys.argv[2])
    if action == "make":
        make(path)
        print("created", path)
        return
    rows, bad = read(path), 0
    for row in rows:
        for problem in problems_in(row):
            print(f"{row['id']}: {problem}")
            bad += 1
    print(f"{len(rows)} tasks, {bad} problems")
    if action == "build":
        if bad:
            raise SystemExit("fix the problems first; nothing was written")
        OUT.write_text(json.dumps({"about": "Benchmark tasks written and labelled by the team without seeing any "
                                            "agent's output. Synthetic students only.",
                                   "tasks": [to_task(r) for r in rows]}, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
