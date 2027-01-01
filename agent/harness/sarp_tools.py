"""The project's tools for the SARP-Agent harness. Each wraps code the project already has:

    predict_continuation  SARP-Net Gradient Boosting model (agent/risk_tool.py, same as the dashboard)
    check_eligibility     the agency's case rules (agent/casebook.py)
    search_past_cases     175 real past counselling cases (agent/cases.py)
    get_evidence          the paper's findings: ablation, odds ratios, rates by phase (agent/findings.py)
    ask_counsellor        ends the turn with questions for the counsellor (no guessing)
"""
from __future__ import annotations

import os
from datetime import date

from agent.casebook import ISSUES, assess, guidance, read_case
from agent.cases import CaseLibrary
from agent.harness.tools import Tool, ToolRegistry
from agent.risk_tool import DUE_DILIGENCE_ORDER, RiskTool

BUDGET_BANDS = ["Below 10k", "10-15K", "16-20K"]


_SHARED: dict = {}


def use_shared(risk: RiskTool | None = None, library: CaseLibrary | None = None) -> None:
    """Let the tools use objects the website already loaded (one SARP-Net in memory, same past-case source)."""
    if risk is not None:
        _SHARED["risk"] = risk
    if library is not None:
        _SHARED["library"] = library


def risk_tool() -> RiskTool:
    """Loading the model, data and SHAP explainer takes a few seconds, so do it once."""
    if "risk" not in _SHARED:
        _SHARED["risk"] = RiskTool()
    return _SHARED["risk"]


PREDICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "gpa": {"type": "number", "minimum": 0, "maximum": 5,
                "description": "Latest GPA or CGPA exactly as the counsellor gave it"},
        "gpa_scale": {"type": "number", "enum": [4, 5],
                      "description": "4 for university CGPA, 5 for SSC/HSC GPA; omit if not stated"},
        "country": {"type": "string", "minLength": 2, "description": "Destination country, e.g. Malaysia, UK"},
        "budget_band": {"type": "string", "enum": BUDGET_BANDS,
                        "description": "ONLY if the counsellor literally gave one of these US-dollar bands. "
                                       "For taka or lakh amounts use budget_amount + budget_unit and let the "
                                       "tool convert. Never give both"},
        "budget_amount": {"type": "number", "exclusiveMinimum": 0,
                          "description": "ONLY if the counsellor gave an amount; the number exactly as said "
                                         "(12 lakh -> 12)"},
        "budget_unit": {"type": "string", "enum": ["lakh_taka", "taka", "usd"],
                        "description": "Unit of budget_amount: '12 lakh' -> 12 with lakh_taka"},
        "due_diligence": {"type": "string", "enum": DUE_DILIGENCE_ORDER,
                          "description": "How much the student has researched courses, institutions and costs"},
        "intake": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$",
                   "description": "Target intake as YYYY-MM, e.g. 2027-01"},
        "course": {"type": "string", "description": "Intended course, if known"},
        "institution": {"type": "string", "description": "Intended university, if known"},
    },
    "required": ["gpa", "country", "due_diligence", "intake"],
    "dependentRequired": {"budget_unit": ["budget_amount"]},
    # Exactly one form of budget (seen with Gemma 3: an invented band sent next to the real amount).
    "oneOf": [{"required": ["budget_band"], "not": {"required": ["budget_amount"]}},
              {"required": ["budget_amount"], "not": {"required": ["budget_band"]}}],
    # "12 lakh" is 12 with lakh_taka; a yearly budget above 500 lakh (5 crore) is a unit mistake.
    "allOf": [{"if": {"required": ["budget_unit"], "properties": {"budget_unit": {"const": "lakh_taka"}}},
               "then": {"properties": {"budget_amount": {"maximum": 500}}}}],
}

PREDICT_DESCRIPTION = (
    "Predict how likely a student is to CONTINUE with their study-abroad plan, using SARP-Net, the agency's "
    "Gradient Boosting model trained on 6,000 counselling records (86.4% accuracy, ROC-AUC 0.951). Returns the "
    "continuation probability, a Low/Medium/High risk tier, the main factors behind it (SHAP) with project "
    "evidence, and how the chance changes if the student researches more. Only call this when you know the "
    "student's GPA, destination country, yearly budget, research level (due diligence) and intake; if any is "
    "missing, ask the counsellor instead of guessing."
)


def predict_continuation(**profile) -> dict:
    result = risk_tool().assess(profile)
    warnings = [w["message"] for w in result.get("warnings", [])
                if w["code"] not in ("course_not_given", "institution_not_given", "academic_level_estimated")]
    if result["status"] != "ok":
        return {"status": "incomplete", "missing": result["missing"], "ask_about": result["ask_hint"],
                "warnings": warnings}
    view = result["counsellor_view"]
    return {
        "status": "ok",
        "continuation_probability": view["probability"],
        "risk_tier": view["risk_tier"],
        "top_factors": [{"factor": d["label"], "effect": d["direction"], "shap": d["shap"],
                         "evidence": d["evidence"][:1]} for d in view["drivers"][:3]],
        "if_research_improves": view["due_diligence_what_if"]["probability_if"],
        "warnings": warnings,
        "model": "SARP-Net Gradient Boosting (6,000 records, accuracy 86.4%, ROC-AUC 0.951)",
    }


def predict_tool() -> Tool:
    return Tool("predict_continuation", PREDICT_DESCRIPTION, PREDICT_SCHEMA, predict_continuation)


# ---------------------------------------------------------------------- check_eligibility
def _clip(text: str, n: int = 240) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def rules_date() -> date:
    """Today, or the fixed date in SARP_TODAY (YYYY-MM-DD) so that evaluation runs on different days agree."""
    fixed = os.environ.get("SARP_TODAY")
    return date.fromisoformat(fixed) if fixed else date.today()


def check_eligibility(case_text: str) -> dict:
    """Read the case with the rule-based reader, then apply the agency's eligibility rules."""
    today = rules_date()
    profile, mentioned = read_case(case_text, today)
    result = assess(profile, mentioned, today)
    problems = []
    for g in guidance([i["id"] for i in result["issues"]]):
        problems.append({"problem": g["title"], "severity": g["severity"], "summary": g["summary"],
                         "check_first": g["check"][:3], "ask_the_student": g["ask"][:3],
                         "documents": g["documents"][:3], "pathways": g["pathways"][:4], "tell_the_student": g["tell"]})
    return {"verdict": result["verdict"], "reason": result["reason"],
            "details_read": {k: v for k, v in profile.items() if v is not None},
            "problems": problems,
            "checks": [f"{c['area']}: {c['state']} ({c['note']})" for c in result["checks"]],
            "missing_information": result["missing"]}


ELIGIBILITY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"case_text": {"type": "string", "minLength": 15,
                                 "description": "Everything the counsellor has said about the student in this "
                                                "conversation, in their own words. Do not add facts."}},
    "required": ["case_text"],
}
ELIGIBILITY_DESCRIPTION = (
    "Apply the agency's case rules to a student's situation. Returns an eligibility verdict (Likely eligible, "
    "Potentially eligible, Not yet eligible, Need more information), the problems found (e.g. bank statement "
    "under 28 days, study gap, visa refusal, low English score, missed intake) with what to check, questions "
    "to ask the student, documents and possible pathways, plus missing information. Use this for any question "
    "about whether a student can apply, what the problems are, or what to do next."
)


# ---------------------------------------------------------------------- search_past_cases
def case_library() -> CaseLibrary:
    if "library" not in _SHARED:
        _SHARED["library"] = CaseLibrary()
    return _SHARED["library"]


def search_past_cases(situation: str, problem_types: list[str] | None = None) -> dict:
    scenarios = [s for p in problem_types or [] for s in ISSUES[p]["scenarios"]]
    found = case_library().similar(situation, scenarios, k=3)
    return {"cases": [{"title": c["title"], "destination": c["destination"], "match": c["match"],
                       "what_our_counsellor_advised": [_clip(a) for a in c["advice"][:2]]} for c in found],
            "note": "Real past cases from the agency (training and validation conversations only)."
            if found else "No similar past case found."}


PAST_CASES_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "situation": {"type": "string", "minLength": 5, "description": "Short description of the student's situation"},
        "problem_types": {"type": "array", "items": {"type": "string", "enum": sorted(ISSUES)}, "uniqueItems": True,
                          "description": "Problem types from check_eligibility, if known"},
    },
    "required": ["situation"],
}
PAST_CASES_DESCRIPTION = (
    "Find up to 3 similar real past cases from the agency's counselling conversations, with what our counsellor "
    "advised. Use it to support advice with precedent, ideally after check_eligibility (pass its problem types)."
)


# ---------------------------------------------------------------------- get_evidence
FACTOR_GROUPS = {"due_diligence": "Behavioral", "political_phase": "Phase_Temporal", "budget": "Financial",
                 "academic": "Academic", "destination": "Destination"}


def get_evidence(factor: str) -> dict:
    f = risk_tool().findings
    group = FACTOR_GROUPS[factor]
    lines = [f"Ablation study: removing the {factor.replace('_', ' ')} features lowers model F1 by "
             f"{f.ablation_f1_drop[group]:.3f} (rank {f.ablation_rank(group)} of {len(f.ablation_f1_drop)})."]
    o = f.odds_ratios
    if factor == "due_diligence":
        lines += [f"Continuation by research level, {phase}: " +
                  ", ".join(f"{lvl} {rate * 100:.1f}%" for lvl, rate in levels.items())
                  for phase, levels in f.due_diligence_by_phase.items()]
        a = o["Due_Diligence_Level"]
        lines.append(f"Each step up in due diligence multiplies the odds of continuing by {a[0]:.2f} "
                     f"(95% CI {a[1]:.2f}-{a[2]:.2f}).")
    elif factor == "political_phase":
        lines += [f"Continuation rate, {phase}: {f.phase_rate(phase) * 100:.1f}%"
                  for phase in f.due_diligence_by_phase]
        lines += [f"Odds of continuing, {term} vs Stable: x{v[0]:.3f} (95% CI {v[1]:.3f}-{v[2]:.3f})"
                  for term, v in o.items() if "phase" in term.lower() or term in ("Newly Elected", "Unstable")]
    elif factor == "budget":
        a = o["Budget_Level"]
        lines.append(f"Each budget level up multiplies the odds of continuing by {a[0]:.2f} (95% CI {a[1]:.2f}-{a[2]:.2f}).")
    elif factor == "academic":
        a, g = o["Academic_Level"], o["GPA_z"]
        lines.append(f"Each academic level up multiplies the odds of continuing by {a[0]:.2f} (95% CI {a[1]:.2f}-{a[2]:.2f}); "
                     f"GPA itself is not significant (odds ratio {g[0]:.2f}).")
    return {"factor": factor, "evidence": lines, "source": "Project paper results (6,000 agency records)"}


EVIDENCE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"factor": {"type": "string", "enum": list(FACTOR_GROUPS)}},
    "required": ["factor"],
}
EVIDENCE_DESCRIPTION = (
    "Get the project's research evidence for one factor that affects continuation (from the paper: ablation "
    "study, odds ratios, continuation rates by phase and research level). Use it to explain WHY a factor matters."
)


# ---------------------------------------------------------------------- ask_counsellor
def ask_counsellor(questions: list[str], reason: str | None = None) -> dict:
    return {"asked": questions, "reason": reason}


ASK_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        # Up to 8: with a limit of 4, Gemma 3 kept rejecting its own longer lists instead of answering.
        "questions": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "string", "minLength": 5},
                      "description": "The exact details you need from the counsellor"},
        "reason": {"type": "string", "description": "Why you need them, in one short sentence"},
    },
    "required": ["questions"],
}
ASK_DESCRIPTION = (
    "Ask the counsellor for details you need but were not given (e.g. GPA, budget, intake, research level, "
    "destination). This ends your turn and waits for their reply. Always use this instead of guessing a value."
)


def format_questions(result: dict, eligibility: dict | None = None) -> str:
    """The questions, after the verdict check_eligibility already gave this turn (if it gave one): a counsellor
    must hear "Not yet eligible" now, not only once every other detail is known."""
    lines = []
    if eligibility and eligibility["verdict"] != "Need more information":
        found = "; ".join(p["problem"] for p in eligibility["problems"][:3])
        lines += [f"So far: {eligibility['verdict']}. " + (f"Found: {found}." if found else eligibility["reason"]), ""]
    lines += [f"To assess this case I need a few details{': ' + result['reason'] if result.get('reason') else '.'}"]
    lines += [f"- {q}" for q in result["asked"]]
    return "\n".join(lines)


def sarp_registry() -> ToolRegistry:
    """All tools the agent may use."""
    return ToolRegistry([
        predict_tool(),
        Tool("check_eligibility", ELIGIBILITY_DESCRIPTION, ELIGIBILITY_SCHEMA, check_eligibility),
        Tool("search_past_cases", PAST_CASES_DESCRIPTION, PAST_CASES_SCHEMA, search_past_cases),
        Tool("get_evidence", EVIDENCE_DESCRIPTION, EVIDENCE_SCHEMA, get_evidence),
        Tool("ask_counsellor", ASK_DESCRIPTION, ASK_SCHEMA, ask_counsellor, ends_turn=True),
    ])
