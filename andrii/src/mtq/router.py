"""Rule-based router: which expert answers a question.

Zero cost and easy to explain; the server category is a hint, not the truth (labels are noisy).
- "math": university_knowledge, or questions that look quantitative (LaTeX, formulas, numeric options
  with a calculation cue).
- "rag": the Wikipedia-generated categories (retrieve passages, then answer).
- "letter": everything else (fast zero-shot baseline).
"""

from __future__ import annotations

import re

MATH_CATEGORIES = {"university_knowledge"}
WIKI_CATEGORIES = {"ancient_history", "entertainment", "science_nature", "philosophy_psychology"}
LATEX = re.compile(r"\$|\\frac|\\log|\\sqrt|\\cdot|\\times|\^\{?")
CALC_CUE = re.compile(r"\b(compute|calculate|how many|probability|mean|median|standard deviation|variance|solve|"
                      r"simplify|evaluate|percent|ratio|average|sum|product|remainder|modulo|equation|"
                      r"what is the value|nearest|approximately)\b|\d\s*[\+\-\*/×÷=]\s*\d", re.I)
NUMERIC = re.compile(r"^[\s\$\\{}()\-+.,/%^0-9a-z×·√π=:]*\d[\s\$\\{}()\-+.,/%^0-9a-z×·√π=:]*$", re.I)


def is_numeric_option(text: str) -> bool:
    t = (text or "").strip()
    return bool(NUMERIC.match(t)) and len(t) <= 40


def route(question: dict) -> tuple[str, str]:
    """(expert name, reason)."""
    text = question.get("text") or ""
    options = [o.get("text") or "" for o in question.get("options", [])]
    if question.get("category") in MATH_CATEGORIES:
        return "math", "category"
    if LATEX.search(text) or any(LATEX.search(o) for o in options):
        return "math", "latex"
    numeric = sum(is_numeric_option(o) for o in options)
    if numeric >= 3 and CALC_CUE.search(text):
        return "math", "numeric_options+cue"
    if question.get("category") in WIKI_CATEGORIES:
        return "rag", "wiki_category"
    return "letter", "default"
