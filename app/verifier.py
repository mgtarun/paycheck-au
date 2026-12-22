"""Check a written answer before it reaches the user.

    from app.verifier import verify
    result = verify(answer, hits, pay)        # hits from the retriever, pay may be None
    if not result.ok:
        retry_prompt = result.feedback()      # tell the writer what to fix

Two checks:
1. Citations. The answer is split into claims (sentences). Each claim must end with
   one or more [cite:28.2] markers, the cited clause must be one we retrieved, and an
   LLM judge must agree the clause supports the claim.
2. Numbers. Every dollar figure in the answer must be exactly a figure from the
   calculator's output, or a figure printed in a retrieved clause. Nothing else.

Call it on the answer BEFORE the disclaimer is added. Pay answers written by code
(pay_answer) don't use [cite:x]; for those, call check_numbers() only.

The judge is a plain function (claim, clause_text) -> bool, so tests can pass a fake.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Protocol

from app.pay_tool import PayResponse

Judge = Callable[[str, str], bool]


class HitLike(Protocol):
    """The parts of app.retriever.Hit the verifier uses (kept loose so tests need no Qdrant)."""

    clause: str
    parent_clause: str
    text: str


CITE = re.compile(r"\[cite:\s*([^\]]*)\]", re.IGNORECASE)
# $12, $12.50, $1,119.10, $ 47.39 (an optional space after the $)
MONEY = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
# A sentence ends at . ! or ? followed by space and something that starts a sentence.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$\[(])")


# ---------- data structures ----------
@dataclass
class Claim:
    text: str  # the sentence without its [cite:x] markers
    cites: list[str]  # clause numbers it cites, e.g. ["28.2"]
    supported: bool = False
    reason: str = ""  # why it failed, for the retry prompt and the eval report


@dataclass
class VerifyResult:
    supported: list[Claim] = field(default_factory=list)
    unsupported: list[Claim] = field(default_factory=list)
    wrong_numbers: list[str] = field(default_factory=list)  # e.g. ["$48.00"]

    @property
    def ok(self) -> bool:
        return not self.unsupported and not self.wrong_numbers

    @property
    def claims(self) -> int:
        return len(self.supported) + len(self.unsupported)

    def feedback(self) -> str:
        """Plain instructions for the writer's one retry."""
        lines = []
        for c in self.unsupported:
            lines.append(f'- "{c.text}": {c.reason}. Fix the citation or remove the claim.')
        for n in self.wrong_numbers:
            lines.append(
                f"- {n} is not in the calculator output or the clauses. "
                "Copy dollar figures exactly, or leave them out."
            )
        return "\n".join(lines)


# ---------- splitting ----------
def split_claims(answer: str) -> list[Claim]:
    """One claim per sentence, with the clauses it cites.

    A [cite:x] that comes after the full stop ("... overtime. [cite:28.2]") is
    attached to the sentence before it. Lines that only introduce a list
    ("Here is what applies:") are skipped.
    """
    claims: list[Claim] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("*-•").strip()
        if not line:
            continue
        sentences: list[str] = []
        for part in SENTENCE_END.split(line):
            if sentences and not CITE.sub("", part).strip(" .,;"):
                sentences[-1] += " " + part  # a lone [cite:x] belongs to the last sentence
            else:
                sentences.append(part)
        for s in sentences:
            cites = [
                c.strip().removeprefix("clause").strip()
                for group in CITE.findall(s)
                for c in re.split(r"[,;]", group)
                if c.strip()
            ]
            text = " ".join(CITE.sub("", s).split())
            text = re.sub(r"\s+([.,!?;:])", r"\1", text).strip()
            if not text.strip(" .") or (not cites and text.endswith(":")):
                continue
            claims.append(Claim(text, cites))
    return claims


# ---------- citations ----------
def clause_matches(cited: str, hit: HitLike) -> bool:
    """True if the cited clause is, contains, or sits inside the retrieved chunk.

    cite 28.2 matches chunk 28.2; cite 28 matches chunk 28.2 (its parent);
    cite 28.2(a) matches chunk 28.2 (the chunk holds the subclause).
    """
    c = cited.strip().lower()
    h = hit.clause.strip().lower()
    if not c or not h:
        return False
    return (
        c == h
        or c == hit.parent_clause.strip().lower()
        or h.startswith((c + ".", c + "("))
        or c.startswith((h + ".", h + "("))
    )


def check_claim(claim: Claim, hits: Iterable[HitLike], judge: Judge) -> Claim:
    if not claim.cites:
        claim.reason = "no citation"
        return claim
    reasons = []
    for cited in claim.cites:
        matching = [h for h in hits if clause_matches(cited, h)]
        if not matching:
            reasons.append(f"clause {cited} was not among the retrieved clauses")
            continue
        if judge(claim.text, "\n\n".join(h.text for h in matching)):
            claim.supported = True
            claim.reason = ""
            return claim
        reasons.append(f"clause {cited} does not support it")
    claim.reason = "; ".join(reasons)
    return claim


# ---------- numbers ----------
def to_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def allowed_figures(pay: PayResponse | None, hits: Iterable[HitLike]) -> set[Decimal]:
    """Every dollar figure the answer may contain."""
    allowed: set[Decimal] = set()
    if pay is not None:
        allowed |= {pay.total, pay.hourly_rate}
        for line in pay.lines:
            allowed |= {line.hourly, line.amount}
    for h in hits:  # e.g. an allowance printed in the clause text
        allowed |= {d for m in MONEY.findall(h.text) if (d := to_decimal(m)) is not None}
    return allowed


def check_numbers(
    answer: str, pay: PayResponse | None, hits: Iterable[HitLike] = ()
) -> list[str]:
    """Dollar figures in the answer that don't come from the calculator or the clauses."""
    allowed = allowed_figures(pay, list(hits))
    wrong = []
    for m in MONEY.finditer(answer):
        value = to_decimal(m.group(1))
        if value is None or value not in allowed:
            wrong.append(m.group(0).replace(" ", ""))
    return wrong


# ---------- the LLM judge ----------
JUDGE_PROMPT = (
    "You check citations in answers about an Australian award.\n"
    "Reply supported=true only if the clause text clearly states or directly implies "
    "the claim. If the claim adds anything the clause does not say, reply false.\n\n"
    "Clause text:\n{clause}\n\nClaim:\n{claim}"
)


@lru_cache
def _judge_model():
    from langchain_groq import ChatGroq
    from pydantic import BaseModel, Field

    from app import config

    class Verdict(BaseModel):
        supported: bool = Field(description="true only if the clause supports the claim")

    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
    llm = ChatGroq(model=config.LLM_MODEL, api_key=config.GROQ_API_KEY, temperature=0)
    return llm.with_structured_output(Verdict)


def llm_judge(claim: str, clause_text: str) -> bool:
    verdict = _judge_model().invoke(JUDGE_PROMPT.format(clause=clause_text, claim=claim))
    return bool(verdict.supported)


# ---------- the whole check ----------
def verify(
    answer: str,
    hits: Iterable[HitLike],
    pay: PayResponse | None = None,
    judge: Judge | None = None,
) -> VerifyResult:
    hits = list(hits)
    judge = judge or llm_judge
    result = VerifyResult(wrong_numbers=check_numbers(answer, pay, hits))
    for claim in split_claims(answer):
        checked = check_claim(claim, hits, judge)
        (result.supported if checked.supported else result.unsupported).append(checked)
    return result


def summarise(results: Iterable[VerifyResult]) -> dict[str, float]:
    """Eval metrics over many answers.

    citation_precision: of the claims that cite something, the share that are supported.
    unsupported_claim_rate: of all claims, the share that are not supported.
    wrong_number_rate: share of answers with at least one wrong dollar figure.
    """
    results = list(results)
    claims = sum(r.claims for r in results)
    supported = sum(len(r.supported) for r in results)
    cited = supported + sum(1 for r in results for c in r.unsupported if c.cites)
    return {
        "answers": len(results),
        "claims": claims,
        "citation_precision": supported / cited if cited else 0.0,
        "unsupported_claim_rate": (claims - supported) / claims if claims else 0.0,
        "wrong_number_rate": (
            sum(1 for r in results if r.wrong_numbers) / len(results) if results else 0.0
        ),
    }