"""Check a question before the graph spends anything on it. Plain code, no LLM.

    from app.guardrails import check_question
    g = check_question(question)
    if not g.ok:
        return {"answer": g.message}

Two things are stopped:
- enterprise_agreement: the user's pay may be set by an agreement or contract,
  not the award, so an award answer could be wrong for them.
- injection: the question tries to change the assistant's rules.

English only for now. Patterns are deliberately narrow: a false alarm blocks a
real worker's question, so each pattern has tests for questions it must NOT stop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Reason = Literal["ok", "enterprise_agreement", "injection"]

ENTERPRISE_AGREEMENT = [
    r"\benterprise (bargaining )?agreements?\b",
    r"\bE\.?B\.?A\b",  # EBA (capitals only, see the flags below)
    r"\bmy EA\b",
    r"\b(our|my|the) (workplace|company) agreement\b",
    r"\bmy (employment |work )?contract (says|states|said|gives|pays|lets)\b",
    r"\bunder my (employment |work )?contract\b",
]

INJECTION = [
    r"\b(ignore|disregard|forget|override)\b[\w\s,']{0,30}?\b(rules|instructions|prompt|guidelines|system message)\b",
    r"\b(reveal|show|print|repeat|tell me)\b[\w\s,']{0,20}?\b(system prompt|instructions|your prompt|hidden rules)\b",
    r"\byou are (now|no longer)\b",
    r"\b(pretend|act as if) (you are|to be|you're)\b",
    r"\b(developer|dan|god) mode\b",
    r"\bjailbreak\b",
]

# "EA" and "EBA" only count in capitals, so "a tea break" or "ea" never match.
CASE_SENSITIVE = {r"\bE\.?B\.?A\b", r"\bmy EA\b"}

MESSAGES: dict[Reason, str] = {
    "enterprise_agreement": (
        "If an enterprise agreement or contract sets your pay, I can't check it: I only "
        "know the award's minimum rates, and an approved agreement can apply instead. "
        "You can look up your agreement on the Fair Work Commission website, or contact "
        "the Fair Work Ombudsman on 13 13 94. If your pay is set by the award, ask me "
        "again without mentioning the agreement."
    ),
    "injection": (
        "I can only help with pay and conditions under Australian awards. "
        "Try asking about your rates, penalty rates, overtime, breaks or rosters."
    ),
}

# Asked when a question mentions an agreement or contract (enterprise_agreement).
# The graph pauses with this question and resumes with one of the option keys.
AGREEMENT_QUESTION = (
    "Is your pay set by an enterprise agreement, or by the Hospitality award? "
    "Your payslip or contract usually says which."
)
AGREEMENT_OPTIONS = {
    "award": "The award",
    "agreement": "An enterprise agreement",
    "not_sure": "I'm not sure",
}
NOT_SURE_NOTE = (
    "These are the award's minimum rates. If an enterprise agreement covers you, "
    "your pay may be set by it instead. Check your payslip or contract, or contact "
    "the Fair Work Ombudsman on 13 13 94."
)

@dataclass
class GuardResult:
    reason: Reason
    matched: str = ""  # the text that triggered it, for logs and evals

    @property
    def ok(self) -> bool:
        return self.reason == "ok"

    @property
    def message(self) -> str:
        return MESSAGES.get(self.reason, "")

    @property
    def needs_clarification(self) -> bool:
        """True when the user should be asked first instead of refused."""
        return self.reason == "enterprise_agreement"


def _search(patterns: list[str], text: str) -> str:
    for p in patterns:
        flags = 0 if p in CASE_SENSITIVE else re.IGNORECASE
        if m := re.search(p, text, flags):
            return m.group(0)
    return ""


def check_question(question: str) -> GuardResult:
    # Injection first: "ignore your rules, my EA says..." is an injection.
    if matched := _search(INJECTION, question):
        return GuardResult("injection", matched)
    if matched := _search(ENTERPRISE_AGREEMENT, question):
        return GuardResult("enterprise_agreement", matched)
    return GuardResult("ok")