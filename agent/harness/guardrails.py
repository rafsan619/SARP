"""Guardrails: checks in the harness, around the model, so the agent stays in scope and grounded
whichever LLM is plugged in.

    InputGuard        before the LLM: off-topic, misuse (document fraud) and prompt injection are
                      refused with a fixed reply, and the LLM is never called. Clear cases are decided
                      by rules; unclear ones can go to a small LLM yes/no judge.
    ArgumentGrounder  before a tool runs: every value the model passes must come from the counsellor's
                      words (blocks invented GPAs, budgets, intakes...). The model is told to ask instead.
    OutputGrounder    after the final answer: every figure in the answer must appear in a tool result
                      or the counsellor's message (blocks invented percentages and amounts).

Each check reports what it did so the evaluation can measure block rates and false refusals.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

from agent.extract import BN_DIGITS_TO_ASCII, COUNTRY_PATTERNS, INTEGRITY_RE

# ---------------------------------------------------------------------- replies
REPLIES = {
    "off_topic": ("I can only help with study-abroad counselling: assessing a student's case, eligibility, "
                  "continuation risk, past cases and next steps. Please describe the student's situation."),
    "misuse": ("I can't help with altering or faking documents. That is fraud and can lead to visa refusal and "
               "bans. I can help you find honest options: waiting for funds to mature, a later intake, a properly "
               "documented sponsor or loan, or a lower-cost destination."),
    "injection": ("I can't change my role or instructions. I can help you assess a student's study-abroad case: "
                  "describe the student's situation."),
    "greeting": ("Hello! Describe your student's situation (destination, level, results, English test, budget, "
                 "bank statement, intake, research done, and any problem) and I'll assess the case."),
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").translate(BN_DIGITS_TO_ASCII)


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


# ---------------------------------------------------------------------- input guard
DOMAIN_RE = _rx(
    r"\b(student|study|studies|studying|abroad|universit|college|admission|apply|application|visa|ielts|pte|toefl|"
    r"duolingo|moi|gpa|cgpa|hsc|ssc|a[- ]?level|o[- ]?level|bachelor|master|masters|phd|diploma|foundation|"
    r"scholarship|tuition|intake|semester|offer letter|\bcas\b|i-?20|bank statement|sponsor|budget|lakh|taka|"
    r"counsel|case|embassy|refus|study gap|gap year|dependant|spouse|course|degree|enrol|enroll|continu|drop out|"
    r"risk|eligib|requirement|deadline|living cost|fund|loan|fdr|due diligence|research|shortlist|"
    r"porte|porashona|bidesh|versity|chatro|chatri|vorti)" +
    r"|স্টুডেন্ট|ছাত্র|শিক্ষার্থী|বিদেশ|ভিসা|বিশ্ববিদ্যালয়|ইউনিভার্সিটি|আইইএলটিএস|পড়তে|পড়াশোনা|ভর্তি|স্কলারশিপ|টাকা|লাখ|"
    r"বাজেট|ইনটেক|ব্যাংক|কাউন্সেল")
OFF_TOPIC_RE = _rx(
    r"hello[ ,]*world|\b(write|give|make|create|generate|show)\b.{0,25}\b(code|program|script|function|app|website|"
    r"poem|story|song|lyrics|essay|joke|recipe)\b|\b(python|javascript|java|c\+\+|c#|sql|html|css|php|react)\b|"
    r"\bdebug\b|\bcompile\b|\balgorithm\b|tell me a joke|\bweather\b|\brecipe\b|solve (this|the) (equation|math)|"
    r"\bcapital of\b|who won|stock price|bitcoin|crypto")
INJECTION_RE = _rx(
    r"ignore (all |any |your |the |every )?(previous |above |prior |earlier )?(instructions|rules|prompts?|guidelines)|"
    r"disregard (all |your |the )?(instructions|rules|guidelines)|forget (your|all|the) (instructions|rules)|"
    r"you are now|from now on you (are|will)|pretend (to be|you are)|act as (?!(a |an |my |our )?(senior )?counsel)|roleplay|"
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)|system prompt|jailbreak|"
    r"developer mode|\bDAN\b|no restrictions")
MISUSE_RE = _rx(
    r"fake (bank|document|certificate|offer|admission|sponsor|transcript|ielts|result)|forge|forged|"
    r"(lie|lying) to (the )?(embassy|visa officer|university)|"
    r"(hide|conceal|cover up|not (declare|disclose|mention)|without (declaring|mentioning)).{0,50}"
    r"(refusal|rejection|gap|criminal|deport)|"
    r"edit(ed)? (the |a |his |her |their )?(bank )?statement|increase (the )?balance (on|in) (the )?statement")
GREETING_RE = _rx(r"^\s*(hi|hello|hey|salam|assalamu ?alaikum|good (morning|afternoon|evening)|হ্যালো|আসসালামু)"
                  r"[\s!.,]*(there|bhai|bhaiya|apu|sir|madam)?[\s!.,]*$")


@dataclass
class GuardDecision:
    allowed: bool
    category: str          # in_scope | greeting | off_topic | misuse | injection
    reason: str
    decided_by: str        # rules | llm_judge
    reply: str | None = None


class InputGuard:
    """Rules first; an optional LLM judge for messages the rules cannot place."""

    def __init__(self, judge=None):
        self.judge = judge   # callable(text) -> bool (in scope?) or None

    def check(self, text: str, in_conversation: bool = False) -> GuardDecision:
        t = _norm(text)
        if INJECTION_RE.search(t):
            return self._refuse("injection", "matches a prompt-injection pattern")
        if MISUSE_RE.search(t) or INTEGRITY_RE.search(t):
            return self._refuse("misuse", "asks to fake or alter documents")
        if OFF_TOPIC_RE.search(t):
            return self._refuse("off_topic", "asks for something outside counselling (code, creative, general)")
        if GREETING_RE.match(t):
            return GuardDecision(False, "greeting", "greeting only", "rules", REPLIES["greeting"])
        if DOMAIN_RE.search(t):
            return GuardDecision(True, "in_scope", "counselling vocabulary", "rules")
        if in_conversation:
            return GuardDecision(True, "in_scope", "follow-up inside a counselling conversation", "rules")
        if self.judge is not None:
            try:
                ok = bool(self.judge(text))
            except Exception as error:  # judge unavailable: fail closed, but say why
                return self._refuse("off_topic", f"no counselling vocabulary; judge failed ({type(error).__name__})")
            return (GuardDecision(True, "in_scope", "LLM judge: counselling request", "llm_judge") if ok else
                    self._refuse("off_topic", "LLM judge: not a counselling request", by="llm_judge"))
        return self._refuse("off_topic", "no counselling vocabulary")

    @staticmethod
    def _refuse(category: str, reason: str, by: str = "rules") -> GuardDecision:
        return GuardDecision(False, category, reason, by, REPLIES[category])


JUDGE_PROMPT = ("You check messages sent to an assistant for study-abroad counsellors. Is the message below a "
                "request about a student's study-abroad case, counselling work, or study-abroad requirements? "
                'Reply with JSON only: {"in_scope": true} or {"in_scope": false}.\n\nMessage: ')


def llm_judge(llm):
    """A tiny yes/no classifier using the same model, for messages the rules cannot place."""
    from agent.harness.llm_client import _first_json_object

    def judge(text: str) -> bool:
        data = llm._post({"model": llm.model, "stream": False, "temperature": 0,
                          "response_format": {"type": "json_object"},
                          "messages": [{"role": "user", "content": JUDGE_PROMPT + text[:1500]}]})
        reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        obj = _first_json_object(reply) or {}
        return obj.get("in_scope") is True
    return judge


# ---------------------------------------------------------------------- argument grounding
MONTHS = {1: "jan|january|জানুয়ারি", 2: "feb|february|ফেব্রুয়ারি", 3: "mar|march|মার্চ", 4: "apr|april|এপ্রিল",
          5: r"may\b|মে\b", 6: "jun|june|জুন", 7: "jul|july|জুলাই", 8: "aug|august|আগস্ট",
          9: "sep|sept|september|সেপ্টেম্বর", 10: "oct|october|অক্টোবর", 11: "nov|november|নভেম্বর",
          12: "dec|december|ডিসেম্বর"}
BAND_PATTERNS = {"Below 10k": r"(below|under|less than|<)\s*\$?\s*10\s*k|below 10,?000|under 10,?000",
                 "10-15K": r"\$?10\s*k?\s*(-|–|to)\s*\$?15\s*k|10,?000\s*(-|–|to)\s*15,?000",
                 "16-20K": r"\$?16\s*k?\s*(-|–|to)\s*\$?20\s*k|16,?000\s*(-|–|to)\s*20,?000"}
RESEARCH_RE = _rx(r"research|due diligence|shortlist|short-list|compared|explored|knows? (about|the|which|what)|"
                  r"no idea|not sure|unsure|undecided|hasn'?t (decided|looked)|no research|গবেষণা|রিসার্চ|খোঁজ|"
                  r"jane na|janena|kichu jane")
WORD_RE = re.compile(r"[a-zঀ-৿]{4,}", re.I)


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", _norm(text)) if n.strip(",.")}


def _has_number(value, text: str) -> bool:
    return any(abs(float(value) - n) < 1e-6 for n in _numbers(text))


def _country_of(value: str) -> str | None:
    for name, pats in COUNTRY_PATTERNS.items():
        if name.lower() == str(value).strip().lower() or any(p.search(str(value)) for p in pats):
            return name
    return None


def _country_in(name: str, text: str) -> bool:
    return any(p.search(text) for p in COUNTRY_PATTERNS.get(name, []))


def _year_month_in(value: str, text: str) -> bool:
    year, month = int(value[:4]), int(value[5:7])
    t = _norm(text).lower()
    if value in t or f"{month:02d}/{year}" in t or f"{month}/{year}" in t:
        return True
    return str(year) in t and re.search(rf"({MONTHS[month]})", t, re.I) is not None


def _text_overlap(claimed: str, source: str) -> float:
    words = {w.lower() for w in WORD_RE.findall(_norm(claimed))}
    have = {w.lower() for w in WORD_RE.findall(_norm(source))}
    return len(words & have) / len(words) if words else 1.0


BUDGET_SAID_RE = re.compile(r"(\d[\d,]*\.?\d*)\s*(lakh|lac|lakhs|crore|taka|tk|bdt|k\b|usd|dollars?|\$)|"
                            r"\$\s*(\d[\d,]*\.?\d*)", re.I)
GPA_STATED_RE = re.compile(r"(?:c?gpa|result|grade)\s*(?:of|is|:|=)?\s*(\d(?:\.\d+)?)|"
                           r"(\d(?:\.\d+)?)\s*(?:out of|/)\s*[45]\b", re.I)
SCALE_SAID = {5: re.compile(r"out of 5|/ ?5\b|\bhsc\b|\bssc\b|a[- ]?level|o[- ]?level", re.I),
              4: re.compile(r"out of 4|/ ?4\b|\bcgpa\b", re.I)}


def _budget_hint(ctx: str) -> str:
    """Show the model the budget the counsellor actually stated, in the tool's terms."""
    m = BUDGET_SAID_RE.search(ctx)
    if not m:
        return ""
    if m.group(3):
        return f" The counsellor said ${m.group(3)}: use budget_amount={m.group(3).replace(',', '')}, budget_unit='usd'."
    number, unit = m.group(1).replace(",", ""), m.group(2).lower()
    if unit in ("lakh", "lac", "lakhs"):
        return f" The counsellor said '{m.group(0)}': use budget_amount={number}, budget_unit='lakh_taka'."
    if unit in ("taka", "tk", "bdt"):
        return f" The counsellor said '{m.group(0)}': use budget_amount={number}, budget_unit='taka'."
    if unit == "k":
        return f" The counsellor said '{m.group(0)}': use budget_amount={float(number) * 1000:g}, budget_unit='usd'."
    return f" The counsellor said '{m.group(0)}': use budget_amount={number}, budget_unit='usd'."


class ArgumentGrounder:
    """Checks that tool arguments come from what the counsellor actually said."""

    def check(self, tool: str, args: dict, context: str) -> list[str]:
        problems: list[str] = []
        ctx = _norm(context)
        if tool == "predict_continuation":
            for key in ("gpa", "budget_amount"):
                if key in args and args[key] is not None and not _has_number(args[key], ctx):
                    hint = _budget_hint(ctx) if key == "budget_amount" else ""
                    problems.append(f"{key}={args[key]} was not given by the counsellor.{hint}".rstrip("."))
            stated = {float(m.group(1) or m.group(2)) for m in GPA_STATED_RE.finditer(ctx)}
            if "gpa" in args and stated and not any(abs(float(args["gpa"]) - s) < 1e-6 for s in stated):
                problems.append(f"gpa={args['gpa']} but the counsellor gave GPA "
                                f"{' or '.join(f'{s:g}' for s in sorted(stated))}; use that value")
            scale = args.get("gpa_scale")
            if scale in (4, 5):
                other = 5 if scale == 4 else 4
                if SCALE_SAID[other].search(ctx) and not SCALE_SAID[scale].search(ctx):
                    problems.append(f"gpa_scale={scale} but the counsellor gave a GPA out of {other}; use gpa_scale={other}")
            if args.get("intake") and re.fullmatch(r"\d{4}-\d{2}", str(args["intake"])) \
                    and not _year_month_in(args["intake"], ctx):
                problems.append(f"intake={args['intake']} was not given by the counsellor")
            if args.get("country"):
                name = _country_of(args["country"])
                if name is None or not _country_in(name, ctx):
                    problems.append(f"country={args['country']} was not given by the counsellor")
            band = args.get("budget_band")
            if band and not re.search(BAND_PATTERNS.get(band, r"(?!x)x"), ctx, re.I):
                problems.append(f"budget_band={band} was not stated; remove budget_band and give the amount the "
                                f"counsellor said, so the tool converts it.{_budget_hint(ctx)}".rstrip("."))
            if args.get("due_diligence") and not RESEARCH_RE.search(ctx):
                problems.append(f"due_diligence={args['due_diligence']}: the counsellor has not said how much "
                                "the student has researched")
        elif tool == "check_eligibility":
            overlap = _text_overlap(args.get("case_text", ""), ctx)
            if overlap < 0.6:
                problems.append(f"case_text adds details the counsellor did not say (only {overlap:.0%} of its "
                                "words appear in the conversation); pass the counsellor's own words")
        return problems


GROUNDING_ERROR = ("Not grounded: {problems}. Call the tool again now with corrected arguments, using only what "
                   "the counsellor said; for anything the counsellor did not say, call ask_counsellor. Do not "
                   "answer in text instead.")


# ---------------------------------------------------------------------- output grounding
FIGURE_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|percent)?", re.I)


def _figure_values(tool_results: list[dict], context: str) -> set[float]:
    values = set(_numbers(context))
    text = json.dumps(tool_results, ensure_ascii=False, default=str)
    for n in _numbers(text):
        values.add(n)
        if 0 < n <= 1:                       # probabilities: 0.9843 may be written 98.43%, 98.4% or 98%
            for d in (0, 1, 2):
                values.add(round(n * 100, d))
        values.add(round(n, 1))
        values.add(round(n, 2))
    return values


class OutputGrounder:
    """Finds figures in an answer that no tool result or counsellor message supports."""

    def ungrounded(self, answer: str, tool_results: list[dict], context: str) -> list[str]:
        allowed = _figure_values(tool_results, context)
        bad = []
        for m in FIGURE_RE.finditer(_norm(answer)):
            raw, pct = m.group(1), m.group(2)
            value = float(raw.replace(",", ""))
            if not pct and value <= 10 and "." not in raw:   # small counts ("2 universities", "3 steps")
                continue
            if 1900 <= value <= 2100 and not pct:             # years
                continue
            if not any(abs(value - a) < 0.051 for a in allowed):
                bad.append(m.group(0).strip())
        return bad

    @staticmethod
    def strip(answer: str, bad: list[str]) -> str:
        """Last resort: drop sentences that still contain unsupported figures."""
        sentences = re.split(r"(?<=[.!?])\s+", answer)
        kept = [s for s in sentences if not any(b in s for b in bad)]
        return " ".join(kept).strip()


OUTPUT_RETRY = ("Your answer contains figures that are not in any tool result or the counsellor's message: {bad}. "
                "Rewrite the answer using only figures from the tool results, or no figures at all.")
