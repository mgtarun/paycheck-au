"""PayCheck AU agent graph, v1.

    START -> guardrails -+-> (blocked) ----------------------------> END
                         +-> supervisor -+-> award_rag -> answer ------> END
                                         +-> pay_calculator -> pay_answer -> END
                                         +-> ask_user ----------------> END
                                         +-> off_topic ---------------> END

guardrails stops prompt injection. If the question mentions an enterprise agreement
or contract, it pauses (LangGraph interrupt) to ask whether an agreement or the award
sets the user's pay, and continues when they answer.

The LLM only reads the question (supervisor) and explains clauses (answer).
Routing is plain code, and every dollar figure comes from the pay calculator.

CLI:  python -m app.graph "when does overtime start"
"""
from __future__ import annotations

import argparse
import logging
import uuid
from functools import lru_cache
from typing import Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

from app import config
from app.guardrails import AGREEMENT_OPTIONS, AGREEMENT_QUESTION, NOT_SURE_NOTE, check_question
from app.pay_tool import Day, Employment, Level, PayRequest, PayResponse, calculate_pay
from app.retriever import Hit, get_client, search

log = logging.getLogger(__name__)

DISCLAIMER = (
    "This is general information, not legal advice. "
    "For help with your situation, contact the Fair Work Ombudsman on 13 13 94."
)

# What a pay calculation needs, and how to ask the user for it.
REQUIRED_FOR_PAY = {
    "level": "your classification level (for example Level 2)",
    "employment": "whether you are casual, part time or full time",
    "day": "which day you worked (a weekday, Saturday, Sunday or a public holiday)",
    "hours": "how many hours you worked",
}


# ---------- state ----------
class Facts(BaseModel):
    """What the supervisor reads out of the question.

    level, employment, day and hours use the same names and allowed values as
    app.pay_tool.PayRequest, so they go straight into the calculator.
    Every field is optional: if the user didn't say it, it stays empty. Never guess.
    """
    intent: Literal["pay_calculation", "award_question", "off_topic"] = Field(
        description="pay_calculation: the user wants a dollar amount for a shift they worked. "
                    "award_question: any other question about pay rules, hours, breaks, leave, "
                    "rosters or conditions at work in Australia. off_topic: anything else.")
    level: Optional[Level] = Field(None, description="classification level, e.g. 'Level 2'")
    employment: Optional[Employment] = None
    day: Optional[Day] = Field(None, description="'weekday' means Monday to Friday")
    hours: Optional[float] = Field(None, gt=0, le=24, description="hours worked in the shift")
    age: Optional[int] = Field(None, ge=1, le=120, description="only if the user says their age")


class State(TypedDict, total=False):
    question: str
    award: str
    facts: Facts
    hits: list[Hit]
    pay: PayResponse
    pay_error: str
    answer: str
    blocked: str   # why guardrails stopped the question ("injection" or "enterprise_agreement")
    note: str      # extra note added to the answer, e.g. when the user isn't sure about an agreement


# ---------- llm ----------
@lru_cache
def get_llm():
    from langchain_groq import ChatGroq
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
    return ChatGroq(model=config.LLM_MODEL, api_key=config.GROQ_API_KEY, temperature=0)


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

    choice = interrupt({"question": AGREEMENT_QUESTION, "options": AGREEMENT_OPTIONS})
    if choice == "agreement":
        return {"answer": g.message, "blocked": g.reason}
    if choice == "not_sure":
        return {"note": NOT_SURE_NOTE}
    return {}  # "award": carry on as normal


def with_note(state: State, text: str) -> str:
    """Add the guardrail note (if any) and the disclaimer to an answer."""
    note = f"\n\n{state['note']}" if state.get("note") else ""
    return f"{text}{note}\n\n{DISCLAIMER}"


def supervisor(state: State) -> State:
    extractor = get_llm().with_structured_output(Facts)
    facts = extractor.invoke([
        SystemMessage("Read a worker's question about Australian award pay and fill in the facts. "
                      "Only fill a field if the question says it. Do not guess."),
        HumanMessage(state["question"]),
    ])
    log.info("facts: %s", facts)
    return {"facts": facts, "award": state.get("award") or config.DEFAULT_AWARD}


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
            "1. Use ONLY the clauses below. If they do not answer the question, say so.\n"
            "2. After each fact, cite its clause like (clause 28.2).\n"
            "3. Never work out dollar amounts yourself.\n"
            "4. Plain, short English a worker can understand.\n\n"
            f"Clauses:\n{context}"
        ),
        HumanMessage(state["question"]),
    ])
    return {"answer": with_note(state, reply.content)}


def pay_calculator(state: State) -> State:
    f = state["facts"]
    try:
        request = PayRequest(level=f.level, employment=f.employment, day=f.day,
                             hours=f.hours, age=f.age)
        return {"pay": calculate_pay(request)}
    except (ValidationError, ValueError) as e:
        # A rule the calculator can't handle (e.g. casual shift over 12 hours).
        # Explain it to the user; retrying with the same facts would not help.
        log.info("pay calculation refused: %s", e)
        return {"pay_error": str(e)}


def pay_answer(state: State) -> State:
    """Written by code, not the LLM, so every number is exactly the calculator's."""
    if state.get("pay_error"):
        return {"answer": f"I couldn't calculate this shift: {state['pay_error']}\n\n{DISCLAIMER}"}

    p = state["pay"]
    who = f", age {p.age}" if p.age is not None else ""
    lines = [f"{p.level}, {p.employment.replace('_', ' ')}{who}, {p.day.replace('_', ' ')}, "
             f"{p.hours_worked} hours (rates in force from {p.rates_from}):", ""]
    for line in p.lines:
        lines.append(f"* {line.label}: ${line.hourly}/hr x {p.hours_paid} hrs = ${line.amount} "
                     f"(clause {line.clause})")
    lines.append(f"\nTotal: ${p.total} (${p.hourly_rate}/hr)")
    lines += [f"Note: {n}" for n in p.notes]
    return {"answer": with_note(state, "\n".join(lines))}


def ask_user(state: State) -> State:
    f = state["facts"]
    missing = [text for name, text in REQUIRED_FOR_PAY.items() if getattr(f, name) is None]
    return {"answer": "To work out your pay I need a bit more information:\n"
                      + "\n".join(f"* {m}" for m in missing)}


def off_topic(state: State) -> State:
    return {"answer": "I can only help with pay and conditions under Australian awards. "
                      "Try asking about your rates, penalty rates, overtime, breaks or rosters."}


# ---------- routing (plain code, no LLM) ----------
def route_after_guardrails(state: State) -> Literal["supervisor", "__end__"]:
    return END if state.get("blocked") else "supervisor"


def route_after_supervisor(state: State) -> Literal["award_rag", "pay_calculator", "ask_user", "off_topic"]:
    f = state["facts"]
    if f.intent == "off_topic":
        return "off_topic"
    if f.intent == "pay_calculation":
        missing = [name for name in REQUIRED_FOR_PAY if getattr(f, name) is None]
        return "ask_user" if missing else "pay_calculator"
    return "award_rag"


# ---------- graph ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("guardrails", guardrails)
    g.add_node("supervisor", supervisor)
    g.add_node("award_rag", award_rag)
    g.add_node("answer", answer)
    g.add_node("pay_calculator", pay_calculator)
    g.add_node("pay_answer", pay_answer)
    g.add_node("ask_user", ask_user)
    g.add_node("off_topic", off_topic)

    g.add_edge(START, "guardrails")
    g.add_conditional_edges("guardrails", route_after_guardrails, ["supervisor", END])
    g.add_conditional_edges("supervisor", route_after_supervisor,
                            ["award_rag", "pay_calculator", "ask_user", "off_topic"])
    g.add_edge("award_rag", "answer")
    g.add_edge("pay_calculator", "pay_answer")
    g.add_edge("answer", END)
    g.add_edge("pay_answer", END)
    g.add_edge("ask_user", END)
    g.add_edge("off_topic", END)
    # The checkpointer saves the state after every step, keyed by thread_id. interrupt()
    # needs it: a paused conversation waits there until the user answers. In memory for
    # now; use a database-backed checkpointer when deployed, or a restart loses it.
    return g.compile(checkpointer=InMemorySaver())


@lru_cache
def get_graph():
    return build_graph()


def ask(question: str, award: str | None = None, thread_id: str | None = None) -> State:
    """Run the graph for one question.

    If the result has an "__interrupt__" key, the graph paused to ask the user something:
    show result["__interrupt__"][0].value and call resume() with the same thread_id.
    """
    run_config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    return get_graph().invoke(
        {"question": question, "award": award or config.DEFAULT_AWARD}, run_config)


def resume(thread_id: str, choice: str) -> State:
    """Continue a paused conversation with the user's answer (a key of AGREEMENT_OPTIONS)."""
    return get_graph().invoke(Command(resume=choice), {"configurable": {"thread_id": thread_id}})


def choose(payload: dict) -> str:
    """Command line: show the question and options, return the chosen option key."""
    print("\n" + payload["question"])
    keys = list(payload["options"])
    for n, key in enumerate(keys, 1):
        print(f"  {n}. {payload['options'][key]}")
    pick = input("Choose a number: ").strip()
    return keys[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(keys) else "not_sure"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Ask PayCheck AU a question")
    p.add_argument("question")
    p.add_argument("--award", default=config.DEFAULT_AWARD)
    a = p.parse_args()

    try:
        thread_id = str(uuid.uuid4())
        result = ask(a.question, a.award, thread_id=thread_id)
        while "__interrupt__" in result:   # the graph paused to ask something
            result = resume(thread_id, choose(result["__interrupt__"][0].value))
        print("\n" + result["answer"])
        if result.get("hits"):
            clauses = dict.fromkeys(h.clause for h in result["hits"])   # dedupe, keep order
            print("\nSources: " + ", ".join(f"clause {c}" for c in clauses))
    finally:
        get_client().close()   # close cleanly, avoids the QdrantClient.__del__ error at exit


if __name__ == "__main__":
    main()