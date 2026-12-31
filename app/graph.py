"""PayCheck AU agent graph.

    START -> guardrails -+-> (blocked) -----------------------> END
                         +-> supervisor

    supervisor -+-> award_rag -> answer --------> END    "when does overtime start"
                +-> pay_calculator -> pay_answer -> END  "Level 2 casual, 6 hours Sunday"
                +-> ask_user (pauses) -> read_reply -> back to these same choices
                +-> give_up --------------------> END    still missing facts after MAX_ASKS
                +-> off_topic ------------------> END    "who won the cricket"

guardrails stops prompt injection, in questions and in replies. If the question mentions
an enterprise agreement or contract, it pauses to ask whether an agreement or the award
sets the user's pay, and continues when they answer.

The LLM only reads what the user wrote (supervisor, read_reply) and explains clauses (answer).
Routing is plain code, and every dollar figure comes from the pay calculator.
Shift times ("5pm to 11pm") and breaks are turned into hours by code, never by the LLM, so
evening and night loadings (clause 29.2) are paid on exactly the right hours. Dates work the
same way: the LLM copies "25/12", and app/dates.py finds the date and any public holiday.

Pausing: guardrails and ask_user call interrupt(), and the checkpointer saves the state under
a thread_id (one per conversation). Calling ask() again with that thread_id continues from there.

CLI:  python -m app.graph "when does overtime start"
"""
from __future__ import annotations

import argparse
import logging
import re
import uuid
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from functools import lru_cache
from typing import Literal, Optional, TypedDict
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

from app import config
from app.dates import (DAY_NAMES, YEARS_COVERED, day_type, holiday_name, last_named, read_date,
                       show_date)
from app.guardrails import AGREEMENT_OPTIONS, AGREEMENT_QUESTION, NOT_SURE_NOTE, check_question
from app.pay_calculator import shift_minutes, worked_minutes
from app.pay_tool import Day, Employment, Level, PayRequest, PayResponse, calculate_pay
from app.retriever import Hit, get_client, search
from app.verifier import CITE

log = logging.getLogger(__name__)

DISCLAIMER = (
    "This is general information, not legal advice. "
    "For help with your situation, contact the Fair Work Ombudsman on 13 13 94."
)

# What a pay calculation needs, and how to ask the user for it.
REQUIRED_FOR_PAY = {
    "level": "your classification level (for example Level 2)",
    "employment": "whether you are casual, part time or full time",
    "day": "which day you worked (a date like 25/12, or a day like Friday)",
    "hours": "how many hours you worked (or your start and end times)",
}

# If the LLM puts one of these in date_said, it isn't a date: day already covers it
NOT_A_DATE = re.compile(r"((on )?an? )?(week ?day|week ?night|weekend|public holiday)")
TIME_FORMAT = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")   # 24-hour HH:MM
DayName = Literal["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
ASK_DAY_NAME = "which day of the week the shift started (shifts past midnight are paid by day)"
ASK_DATE = "the date the shift started, day first, like 25/12"
ASK_TIMES = "your start and end times (needed to take your break off)"
ASK_BREAK_PAID = "whether your break was paid or unpaid"
ASK_BREAK_START = "what time each unpaid break started"
ASK_BREAK_MINUTES = "how many minutes each unpaid break was"
MAX_ASKS = 3                  # questions in a row before giving up
BREAK_HINT_AFTER = 5          # hours; unpaid meal breaks start on shifts longer than this (16.2)

LOADING_HINT = ("If any of these hours were between 7pm and 7am, ask again with your start and "
                "end times: evening and night loadings may apply (clause 29.2).")
BREAK_HINT = ("I counted the whole shift as paid. If you had an unpaid break, ask again and say "
              "when it started and how long it was.")


VIC_ONLY = "I only check Victorian public holidays for now. Other states can have different ones."
NO_DATE_HINT = ("I don't know the date, so I didn't check for a public holiday. If it might have "
                "been one, ask again with the date.")


# ---------- state ----------
# The docstrings and field descriptions below are SENT TO THE LLM as the tool's description.
# Write them for the LLM, and never mention our node or function names: it once read
# "read_reply" in one and used that as the tool's name.
class BreakFact(BaseModel):
    """One break the user mentioned. Leave anything they didn't say empty."""
    start: Optional[str] = Field(None, description="when it started, 24-hour HH:MM, e.g. '20:00'")
    minutes: Optional[int] = Field(None, description="how long it was in minutes, e.g. 15")
    paid: Optional[bool] = Field(
        None, description="true if the user says it was paid, false if unpaid. Empty if not said")


class ShiftFacts(BaseModel):
    """What the user said about their shift.

    level, employment, day and hours use the same names and allowed values as
    app.pay_tool.PayRequest, so they go straight into the calculator.
    Every field is optional: if the user didn't say it, it stays empty. Never guess.
    """
    level: Optional[Level] = Field(None, description="classification level, e.g. 'Level 2'")
    employment: Optional[Employment] = None
    day: Optional[Day] = Field(None, description="'weekday' means Monday to Friday")
    day_name: Optional[DayName] = Field(
        None, description="the day of the week, only if the user names it, e.g. 'tuesday'")
    date_said: Optional[str] = Field(
        None, description="when the shift was, copied exactly as the user wrote it, e.g. '25/12', "
                          "'11 December', 'yesterday', 'Boxing Day', '2 weeks ago'. Never convert "
                          "it. Empty if the user only gives a day of the week")
    hours: Optional[float] = Field(None, gt=0, le=24, description="hours worked in the shift")
    age: Optional[int] = Field(None, ge=1, le=120, description="only if the user says their age")
    start_time: Optional[str] = Field(
        None, description="shift start as 24-hour HH:MM, e.g. '17:00' for 5pm. Only if the user says it")
    end_time: Optional[str] = Field(
        None, description="shift end as 24-hour HH:MM, e.g. '23:30' for 11:30pm. Only if the user says it")
    breaks: Optional[list[BreakFact]] = Field(
        None, description="one entry per break: 'two 15 minute breaks' is two entries")


class Facts(ShiftFacts):
    """The facts in a worker's question about their pay."""
    intent: Literal["pay_calculation", "award_question", "off_topic"] = Field(
        description="pay_calculation: the user wants a dollar amount for a shift they worked. "
                    "award_question: any other question about pay rules, hours, breaks, leave, "
                    "rosters or conditions at work in Australia. off_topic: anything else.")


class Reply(ShiftFacts):
    """The facts in a worker's reply to a question about their shift."""
    is_new_question: bool = Field(
        False, description="true only if the user asks something different instead of replying")
    all_breaks_paid: Optional[bool] = Field(
        None, description="if the reply says the breaks were paid (true) or unpaid (false)")


class State(TypedDict, total=False):
    question: str
    award: str
    said: Facts             # exactly what the user said, over all their messages
    facts: Facts            # the same, tidied by code (see resolve). This is what the nodes use
    asks: int               # how many times ask_user has asked in this question
    reply: str              # the user's latest reply to ask_user
    hits: list[Hit]
    pay: PayResponse
    pay_error: str
    notes: list[str]        # extra lines for the pay answer, written by code
    answer: str
    blocked: str            # why guardrails stopped it ("injection" or "enterprise_agreement")
    note: str               # extra note for the answer, e.g. not sure about an agreement
    draft: str              # the writer's answer with [cite:x] markers, before display (for the verifier)


# ---------- llm ----------
@lru_cache
def get_llm():
    from langchain_groq import ChatGroq
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
    return ChatGroq(model=config.LLM_MODEL, api_key=config.GROQ_API_KEY, temperature=0)


def read_into(schema: type[BaseModel], messages: list) -> BaseModel:
    """Ask the LLM to fill in a schema, e.g. Facts. Tries twice, because Groq sometimes
    rejects gpt-oss's answer with a 400 and the same request then works."""
    from groq import BadRequestError
    extractor = get_llm().with_structured_output(schema)
    try:
        return extractor.invoke(messages)
    except BadRequestError as e:
        log.warning("Groq rejected the answer, trying once more: %s", e)
        return extractor.invoke(messages)


# ---------- nodes (node name == function name) ----------
def guardrails(state: State) -> State:
    """Screen the question before any LLM call.

    After the user answers, LangGraph runs this node again from the top and interrupt()
    returns their answer instead of pausing. So nothing before interrupt() may have side
    effects (check_question is plain code, safe to repeat).
    """
    g = check_question(state["question"])
    if g.ok:
        return {}
    if not g.needs_clarification:  # injection: stop, nothing to ask
        return {"answer": g.message, "blocked": g.reason}

    choice = read_choice(interrupt({"question": AGREEMENT_QUESTION, "options": AGREEMENT_OPTIONS}))
    if choice == "agreement":
        return {"answer": g.message, "blocked": g.reason}
    if choice == "not_sure":
        return {"note": NOT_SURE_NOTE}
    return {}  # "award": carry on as normal


def with_note(state: State, text: str) -> str:
    """Add the guardrail note (if any) and the disclaimer to an answer."""
    note = f"\n\n{state['note']}" if state.get("note") else ""
    return f"{text}{note}\n\n{DISCLAIMER}"


READING_RULES = (
    "Only fill a field if the user says it. Do not guess. "
    "Write times in 24-hour HH:MM (5pm is 17:00, midnight is 00:00). "
    "If the user names a day of the week, fill day_name too. "
    "If the user says a date, copy their words into date_said and never work out a date yourself. "
    "Do not work out hours from times, and do not take breaks off the hours."
)


def supervisor(state: State) -> State:
    said = read_into(Facts, [
        SystemMessage("Read a worker's question about Australian award pay and fill in the facts. "
                      + READING_RULES),
        HumanMessage(state["question"]),
    ])
    facts, notes = resolve(said)
    log.info("facts: %s", facts)
    return {"said": said, "facts": facts, "notes": notes, "asks": 0,
            "award": state.get("award") or config.DEFAULT_AWARD}


def ask_user(state: State) -> State:
    """Pause the graph until the user replies.

    When they do, LangGraph runs this node again from the top and interrupt() returns
    the reply. So nothing here may cost money or change anything: no LLM calls.
    """
    reply = interrupt({"question": question_for(missing_facts(state["facts"]))})
    return {"reply": reply, "asks": state["asks"] + 1}


def read_reply(state: State) -> State:
    """Add what the reply says to what we already knew, or start over on a new question."""
    g = check_question(state["reply"])
    if g.reason == "injection":
        return {"answer": g.message, "blocked": g.reason}

    said = state["said"]
    reply = read_into(Reply, [
        SystemMessage("A worker asked about their pay and we asked them for missing details. "
                      "Read their reply and fill in what it says. " + READING_RULES + "\n\n"
                      f"Known so far: {said.model_dump_json(exclude_none=True)}\n"
                      f"We asked: {question_for(missing_facts(state['facts']))}"),
        HumanMessage(state["reply"]),
    ])
    if reply.is_new_question:
        log.info("new question instead of a reply")
        return {**NEW_QUESTION, "question": state["reply"]}
    said = merge(said, reply)
    facts, notes = resolve(said)
    log.info("facts after reply: %s", facts)
    update = {"said": said, "facts": facts, "notes": notes}
    if g.needs_clarification:                     # "Sunday, but my contract says $28"
        update["note"] = NOT_SURE_NOTE
    return update


def give_up(state: State) -> State:
    missing = "\n".join(f"* {m}" for m in missing_facts(state["facts"]))
    return {"answer": with_note(state, f"I can't work out your pay without:\n{missing}\n\n"
                                       "If you're not sure, check your payslip or contract, or ask "
                                       "your manager. Then ask me again.")}


def award_rag(state: State) -> State:
    hits = search(state["question"], award=state["award"])
    log.info("retrieved clauses: %s", [h.clause for h in hits])
    return {"hits": hits}


def answer(state: State) -> State:
    hits = state.get("hits") or []
    if not hits:
        return {"answer": with_note(state, "I couldn't find a clause in the award that answers this.")}

    context = "\n\n".join(f"[clause {h.clause}] {h.text}" for h in hits)
    reply = get_llm().invoke([
        SystemMessage(
            "You answer questions about the Hospitality Industry (General) Award 2020 for workers.\n"
            "Rules:\n"
            "1. Use ONLY the clauses below. Give whatever they DO say that helps the worker, "
"even if it only partly answers the question. If they don't answer it, say the award "
"clauses I found don't cover it. Never mention 'the clauses provided' or 'the context'.\n"
            "2. End every sentence with the clause it comes from, like [cite:28.2]. "
            "If a sentence uses two clauses, write [cite:28.2, 29.1].\n"
            "3. Only cite clause numbers shown in square brackets below. Never invent one.\n"
            "4. Never work out dollar amounts yourself.\n"
            "5. Plain, short English a worker can understand.\n\n"
            f"Clauses:\n{context}"
        ),
        HumanMessage(state["question"]),
    ])
    draft = reply.content
    return {"draft": draft, "answer": with_note(state, show_citations(draft))}


def pay_calculator(state: State) -> State:
    f = state["facts"]
    try:
        start, end = parse_time(f.start_time), parse_time(f.end_time)
        breaks = [(parse_time(b.start), b.minutes) for b in f.breaks or []]
        if start and end:     # also checks the breaks are inside the shift and don't overlap
            hours = Decimal(worked_minutes(start, end, breaks)) / 60
        else:
            hours = Decimal(str(f.hours))
        request = PayRequest(level=f.level, employment=f.employment, day=f.day,
                             hours=hours, age=f.age, start_time=start, end_time=end,
                             shift_date=shift_date(f),
                             breaks=[{"start": bs, "minutes": m} for bs, m in breaks])
        return {"pay": calculate_pay(request)}
    except (ValidationError, ValueError) as e:
        # A rule the calculator can't handle (e.g. casual shift over 12 hours).
        # Explain it to the user; retrying with the same facts would not help.
        log.info("pay calculation refused: %s", e)
        return {"pay_error": plain_error(e)}


def pay_answer(state: State) -> State:
    """Written by code, not the LLM, so every number is exactly the calculator's."""
    if state.get("pay_error"):
        return {"answer": with_note(state, f"I couldn't calculate this shift: {state['pay_error']}")}

    p, f = state["pay"], state["facts"]
    who = f", age {p.age}" if p.age is not None else ""
    when = f", {f.start_time} to {f.end_time}" if f.start_time and f.end_time else ""
    on = known_date(f)
    day = p.day.replace("_", " ") + (f", {show_date(on)}" if on else "")
    lines = [f"{p.level}, {p.employment.replace('_', ' ')}{who}, {day}{when}, "
             f"{fmt_hours(p.hours_worked)} hours (rates in force from {p.rates_from}):", ""]
    for line in p.lines:
        hrs = line.hours if line.hours is not None else p.hours_paid   # loadings cover part of a shift
        lines.append(f"* {line.label}: ${line.hourly}/hr x {fmt_hours(hrs)} hrs = ${line.amount} "
                     f"(clause {line.clause})")
    rate = "" if p.split else f" (ordinary rate ${p.hourly_rate}/hr)"   # a split shift has two rates
    lines.append(f"\nTotal: ${p.total}{rate}")
    notes = list(state.get("notes") or []) + list(p.notes)
    if p.day == "weekday" and not when:
        notes.append(LOADING_HINT)
    if when and not f.breaks and not state["said"].breaks and p.hours_worked > BREAK_HINT_AFTER:
        notes.append(BREAK_HINT)
    if on:
        notes.append(VIC_ONLY)
    elif p.day != "public_holiday":
        notes.append(NO_DATE_HINT)
    lines += [f"Note: {n}" for n in notes]
    return {"answer": with_note(state, "\n".join(lines))}


def off_topic(state: State) -> State:
    return {"answer": "I can only help with pay and conditions under Australian awards. "
                      "Try asking about your rates, penalty rates, overtime, breaks or rosters."}


# ---------- helpers (plain code) ----------
def read_choice(reply: str) -> str:
    """Turn the reply to the agreement question into a key of AGREEMENT_OPTIONS.

    Takes the key, the button label, or typed words like "the award". Anything unclear is
    "not_sure", so the answer carries a warning instead of assuming the award applies.
    """
    text = reply.strip().lower()
    for key, label in AGREEMENT_OPTIONS.items():
        if text in (key, label.lower()):
            return key
    award, agreement = "award" in text, "agreement" in text or "eba" in text.split()
    if award != agreement and "not" not in text.split():
        return "award" if award else "agreement"
    return "not_sure"


def parse_time(value: str | None) -> time | None:
    """'17:30' -> time(17, 30). Anything else -> None (treated as not given)."""
    if not value or not TIME_FORMAT.match(value.strip()):
        return None
    h, m = value.strip().split(":")
    return time(int(h), int(m))


def fmt_hours(h) -> str:
    """6.0 -> '6', 6.50 -> '6.5', 2.333 -> '2.33'."""
    return f"{Decimal(str(h)).quantize(Decimal('0.01')).normalize():f}"

def show_citations(text: str) -> str:
    """Turn the writer's [cite:28.2] markers into readable (clause 28.2) for the user.

    The raw markers stay in state["draft"] for the verifier.
    """
    def readable(m: re.Match) -> str:
        nums = [c.strip().removeprefix("clause").strip()
                for c in re.split(r"[,;]", m.group(1)) if c.strip()]
        if not nums:
            return ""
        return f"(clause{'s' if len(nums) > 1 else ''} {', '.join(nums)})"

    text = CITE.sub(readable, text)
    text = re.sub(r"[ \t]+([.,;!?])", r"\1", text)     # no space before punctuation
    return re.sub(r"[ \t]{2,}", " ", text)               # no double spaces

def plain_error(e: Exception) -> str:
    """The message a person can read, without pydantic's '1 validation error for ...'."""
    if isinstance(e, ValidationError):
        return "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
    return str(e)


def question_for(missing: list[str]) -> str:
    return "To work out your pay I need a bit more information:\n" + "\n".join(f"* {m}" for m in missing)


def merge(said: Facts, reply: Reply) -> Facts:
    """Add a reply to what the user already said. Newer details win."""
    update = {name: getattr(reply, name) for name in ShiftFacts.model_fields
              if name != "breaks" and getattr(reply, name) is not None}
    if reply.day in ("saturday", "sunday", "weekday") and not reply.day_name:
        update["day_name"] = None                 # "it was a Sunday" beats an earlier "Tuesday"
    if reply.date_said:                           # a date beats any earlier day
        update["day_name"] = reply.day_name
        update["day"] = reply.day or ("public_holiday" if said.day == "public_holiday" else None)
    elif names_another_day(said, reply):
        update["date_said"] = None                # "no, it was Sunday" beats an earlier date
    breaks = merge_breaks(said.breaks or [], reply.breaks or [])
    if reply.all_breaks_paid is not None:
        breaks = [b if b.paid is not None else b.model_copy(update={"paid": reply.all_breaks_paid})
                  for b in breaks]
    return said.model_copy(update={**update, "breaks": breaks or None})


def names_another_day(said: Facts, reply: Reply) -> bool:
    """True if the reply gives a day that doesn't fit the date we already had."""
    if not reply.day_name and reply.day in (None, "public_holiday"):
        return False
    on = read_date(said.date_said, today())
    if not on:
        return True
    if reply.day_name:
        return reply.day_name != DAY_NAMES[on.weekday()]
    return reply.day != (DAY_NAMES[on.weekday()] if on.weekday() >= 5 else "weekday")


def merge_breaks(old: list[BreakFact], new: list[BreakFact]) -> list[BreakFact]:
    """Fill the gaps in the breaks we know about, in order.

    old: 15 min, 15 min    reply: 18:00, 20:00  ->  18:00 for 15, 20:00 for 15
    A reply about fewer breaks fills the unfinished ones first and never drops a break.
    """
    merged, free = list(old), list(range(len(old)))
    for i, b in enumerate(new):
        details = b.model_dump(exclude_none=True)
        gaps = [j for j in free if all(getattr(old[j], name) is None for name in details)]
        unfinished = [j for j in free if None in (old[j].start, old[j].minutes)]
        if len(new) >= len(old):
            slot = i if i < len(old) else None    # as many as before: same order
        else:
            slot = next(iter(gaps or unfinished), None)
        if slot is None:
            merged.append(b)
        else:
            merged[slot] = old[slot].model_copy(update=details)
            free.remove(slot)
    return merged


def resolve(said: Facts) -> tuple[Facts, list[str]]:
    """Tidy what the user said into what the calculator needs, plus notes for the answer."""
    facts, notes = resolve_times(resolve_breaks(resolve_day(said)))
    return facts, date_notes(said, facts) + notes


def resolve_breaks(f: Facts) -> Facts:
    """Drop paid breaks (they don't change pay) and any start time that isn't HH:MM."""
    breaks = [b if parse_time(b.start) else b.model_copy(update={"start": None})
              for b in f.breaks or [] if not b.paid]
    return f.model_copy(update={"breaks": breaks})


def resolve_times(f: Facts) -> tuple[Facts, list[str]]:
    """Clean the LLM's times and work out hours from them in code, less unpaid breaks.

    Times win over a stated hours figure, and the user is told if the two disagree.
    Only one of the two times counts as no times.
    """
    start, end = parse_time(f.start_time), parse_time(f.end_time)
    if not (start and end):
        if f.start_time or f.end_time:
            log.info("ignoring incomplete or invalid times: %s to %s", f.start_time, f.end_time)
        return f.model_copy(update={"start_time": None, "end_time": None}), []

    shift = shift_minutes(start, end) / 60
    hours = shift - sum(b.minutes or 0 for b in f.breaks or []) / 60
    notes = []
    # "5pm to 11pm, 6 hours, 30 min unpaid break": both 6 and 5.5 agree with the times.
    if f.hours is not None and min(abs(f.hours - hours), abs(f.hours - shift)) > 0.01:
        notes.append(f"I used your start and end times ({fmt_hours(hours)} hours) rather than "
                     f"{fmt_hours(f.hours)} hours. If you had an unpaid break, ask again and say "
                     f"when it started and how long it was.")
    return f.model_copy(update={"start_time": start.strftime("%H:%M"),
                                "end_time": end.strftime("%H:%M"), "hours": hours}), notes


def resolve_day(f: Facts) -> Facts:
    """The date decides the day type: 25 December -> public_holiday, 27 December -> sunday.

    From here on date_said is the real date ('2026-12-25'), not the user's words.
    If the user says it was a public holiday we believe them: some areas have local ones."""
    if f.date_said and NOT_A_DATE.fullmatch(f.date_said.strip().lower()):
        f = f.model_copy(update={"date_said": None})
    on = known_date(f)
    if not on:
        return f
    day = "public_holiday" if f.day == "public_holiday" else day_type(on)
    if f.day not in (None, day):
        log.info("day %r doesn't match %s, using %r", f.day, on, day)
    return f.model_copy(update={"day": day, "day_name": DAY_NAMES[on.weekday()],
                                "date_said": on.isoformat()})


def date_notes(said: Facts, facts: Facts) -> list[str]:
    """Tell the user when the date changed something they might not expect."""
    on = known_date(facts)
    if not on:
        return []
    notes, holiday = [], holiday_name(on)
    if said.day_name and said.day_name != facts.day_name:
        notes.append(f"You said {said.day_name.title()}, but that date is {show_date(on)}. "
                     "I used the date.")
    if holiday and said.day != "public_holiday":
        text = (f"{show_date(on)} is {holiday}, a public holiday in Victoria, so I used public "
                "holiday rates.")
        if not said.date_said:
            text += " If you meant another week, ask again with the date."
        if holiday == "Melbourne Cup Day":
            text += " Some areas outside Melbourne have a different holiday instead."
        notes.append(text)
    if said.day == "public_holiday" and not holiday and on.year in YEARS_COVERED:
        notes.append(f"{show_date(on)} isn't on the Victorian public holiday list. I used public "
                     "holiday rates because you said it was one. Please check the date.")
    last = on + timedelta(days=1) if crosses_midnight(facts) else on
    if not {on.year, last.year} <= YEARS_COVERED:
        notes.append(f"I don't have the public holidays for {last.year} yet, so I couldn't check "
                     "for one.")
    if on >= next_rate_change():
        notes.append("Award rates usually go up on 1 July, so the real rate may be higher.")
    return notes


def today() -> date:
    return datetime.now(ZoneInfo(config.TIMEZONE)).date()


def next_rate_change() -> date:
    """The next 1 July. We don't have the rates after it yet."""
    now = today()
    return date(now.year + (now >= date(now.year, 7, 1)), 7, 1)


def known_date(f: Facts) -> date | None:
    """The date of the shift, or None if the user hasn't said enough to know it.

    A date wins. Otherwise a day of the week means the most recent one (today counts).
    'A public holiday' or 'a weekday' alone could be any date."""
    if f.date_said:
        return read_date(f.date_said, today())
    if f.day == "public_holiday":
        return None
    name = f.day_name or (f.day if f.day in DAY_NAMES else None)
    return last_named(name, today()) if name else None


def shift_date(f: Facts) -> date:
    """The date the calculator checks times against and picks rates for.

    The real date if we know it. A weekday shift with times but no date or day name -> the
    most recent Monday to Friday. Otherwise today, in Australian time: the server clock is
    UTC, which near 1 July could pick last year's rates."""
    if on := known_date(f):
        return on
    now = today()
    if f.start_time and f.day == "weekday":
        back = max(0, now.weekday() - 4)          # Saturday -> 1 day back, Sunday -> 2
        return now - timedelta(days=back)
    return now


def crosses_midnight(f: Facts) -> bool:
    start, end = parse_time(f.start_time), parse_time(f.end_time)
    return bool(start and end and end <= start and end != time(0))   # 00:00 is still that day


def missing_facts(f: Facts) -> list[str]:
    """What still has to be asked before the calculator can run."""
    required = dict(REQUIRED_FOR_PAY)
    breaks = f.breaks or []                       # paid ones are already dropped
    unsure = any(b.paid is None for b in breaks)
    details = []
    if unsure:
        details.append(ASK_BREAK_PAID)            # ask this first: a paid break needs nothing else
    elif breaks:
        if not f.start_time:
            required.pop("hours")                 # taking a break off needs the times, not just hours
            details.append(ASK_TIMES)
        if any(b.start is None for b in breaks):
            details.append(ASK_BREAK_START)
        if any(b.minutes is None for b in breaks):
            details.append(ASK_BREAK_MINUTES)
    missing = [text for name, text in required.items() if getattr(f, name) is None] + details
    if f.date_said and not known_date(f):         # "2 weeks ago", "31/2": ask, never guess
        return [m for m in missing if m != required["day"]] + [ASK_DATE]
    if crosses_midnight(f) and not known_date(f):  # the next day's rate depends on it
        if f.day == "weekday":
            missing.append(ASK_DAY_NAME)
        elif f.day == "public_holiday":
            missing.append(ASK_DATE)              # the next day could be a holiday too
    return missing


# ---------- routing (plain code, no LLM) ----------
def route_after_guardrails(state: State) -> Literal["supervisor", "__end__"]:
    return END if state.get("blocked") else "supervisor"


def route_after_supervisor(
    state: State,
) -> Literal["award_rag", "pay_calculator", "ask_user", "give_up", "off_topic"]:
    f = state["facts"]
    if f.intent == "off_topic":
        return "off_topic"
    if f.intent == "award_question":
        return "award_rag"
    if not missing_facts(f):
        return "pay_calculator"
    return "ask_user" if state.get("asks", 0) < MAX_ASKS else "give_up"


def route_after_reply(
    state: State,
) -> Literal["guardrails", "award_rag", "pay_calculator", "ask_user", "give_up", "off_topic", "__end__"]:
    if state.get("blocked"):
        return END
    if state.get("facts") is None:                # a new question: screen it like any other
        return "guardrails"
    return route_after_supervisor(state)


# ---------- graph ----------
# A thread keeps its state between questions, so each new question clears the last one's.
NEW_QUESTION: State = {"said": None, "facts": None, "asks": 0, "reply": None, "hits": None,
                       "pay": None, "pay_error": None, "notes": None, "answer": None,
                       "blocked": None, "note": None, "draft": None}


@lru_cache
def get_checkpointer():
    """Where paused conversations are saved. In memory: lost on restart and not shared
    between servers, so swap this for a database one before deploying."""
    # Our own types must be listed, or LangGraph will refuse to load them in a later version.
    ours = [Facts, BreakFact, Hit, PayResponse]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=ours))


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("guardrails", guardrails)
    g.add_node("supervisor", supervisor)
    g.add_node("ask_user", ask_user)
    g.add_node("read_reply", read_reply)
    g.add_node("give_up", give_up)
    g.add_node("award_rag", award_rag)
    g.add_node("answer", answer)
    g.add_node("pay_calculator", pay_calculator)
    g.add_node("pay_answer", pay_answer)
    g.add_node("off_topic", off_topic)

    routes = ["award_rag", "pay_calculator", "ask_user", "give_up", "off_topic"]
    g.add_edge(START, "guardrails")
    g.add_conditional_edges("guardrails", route_after_guardrails, ["supervisor", END])
    g.add_conditional_edges("supervisor", route_after_supervisor, routes)
    g.add_edge("ask_user", "read_reply")
    g.add_conditional_edges("read_reply", route_after_reply, ["guardrails", *routes, END])
    g.add_edge("award_rag", "answer")
    g.add_edge("pay_calculator", "pay_answer")
    g.add_edge("answer", END)
    g.add_edge("pay_answer", END)
    g.add_edge("give_up", END)
    g.add_edge("off_topic", END)
    return g.compile(checkpointer=checkpointer or get_checkpointer())


@lru_cache
def get_graph():
    return build_graph()


def ask(question: str, award: str | None = None, thread_id: str | None = None) -> dict:
    """Send one user message and get the next thing to show them.

    Use the same thread_id for every message in a conversation. If the graph is waiting
    for a reply there, the message is that reply; otherwise it is a new question.

    Returns the final state plus:
      thread_id    pass it back with the next message
      needs_input  True when "answer" is a question for the user
      options      choices to show as buttons ({key: label}), or None for a typed reply
    """
    thread_id = thread_id or str(uuid.uuid4())
    graph, cfg = get_graph(), {"configurable": {"thread_id": thread_id}}
    if graph.get_state(cfg).interrupts:
        result = graph.invoke(Command(resume=question), cfg)
    else:
        result = graph.invoke({**NEW_QUESTION, "question": question,
                               "award": award or config.DEFAULT_AWARD}, cfg)

    out = {k: v for k, v in result.items() if v is not None}
    out.update(thread_id=thread_id, needs_input="__interrupt__" in out, options=None)
    if out["needs_input"]:
        payload = out["__interrupt__"][0].value
        out.update(answer=payload["question"], options=payload.get("options"))
    return out


def resume(thread_id: str, choice: str) -> dict:
    """Continue a paused conversation. The same as ask() with that thread_id."""
    return ask(choice, thread_id=thread_id)


def read_input(options: dict | None) -> str:
    """Command line: get the user's reply, by number if there are options."""
    keys = list(options or {})
    for n, key in enumerate(keys, 1):
        print(f"  {n}. {options[key]}")
    reply = input("\nYou: ").strip()
    return keys[int(reply) - 1] if reply.isdigit() and 1 <= int(reply) <= len(keys) else reply


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Ask PayCheck AU a question")
    p.add_argument("question")
    p.add_argument("--award", default=config.DEFAULT_AWARD)
    a = p.parse_args()

    try:
        result = ask(a.question, a.award)
        print("\n" + result["answer"])
        while result["needs_input"]:
            result = ask(read_input(result["options"]), thread_id=result["thread_id"])
            print("\n" + result["answer"])
        if result.get("hits"):
            clauses = dict.fromkeys(h.clause for h in result["hits"])   # dedupe, keep order
            print("\nSources: " + ", ".join(f"clause {c}" for c in clauses))
    finally:
        get_client().close()   # close cleanly, avoids the QdrantClient.__del__ error at exit


if __name__ == "__main__":
    main()