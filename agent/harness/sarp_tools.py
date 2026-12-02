"""The project's tools for the SARP-Agent harness.

Step 2 of the plan has one tool, `predict_continuation`, which wraps the SARP-Net Gradient Boosting
model (agent/risk_tool.py, the same code as the dashboard). More tools (eligibility rules, past cases,
findings evidence, asking the counsellor) are added in Step 3.
"""
from __future__ import annotations

from functools import lru_cache

from agent.harness.tools import Tool, ToolRegistry
from agent.risk_tool import DUE_DILIGENCE_ORDER, RiskTool

BUDGET_BANDS = ["Below 10k", "10-15K", "16-20K"]


@lru_cache(maxsize=1)
def risk_tool() -> RiskTool:
    """Loading the model, data and SHAP explainer takes a few seconds, so do it once."""
    return RiskTool()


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


def sarp_registry() -> ToolRegistry:
    """All tools the agent may use (Step 2: SARP-Net only)."""
    return ToolRegistry([predict_tool()])
