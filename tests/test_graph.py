"""Tests for the agent graph in app/graph.py.

No Groq key, models or Qdrant needed: the LLM and search are faked. The pay path
uses the real calculator on the fixture CSVs (tests/conftest.py).
"""
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage

import app.graph as G
from app.retriever import Hit


class FakeLLM:
    """Stands in for Groq. Returns fixed facts and a fixed answer, and records prompts."""

    def __init__(self, facts):
        self.facts = facts
        self.prompts = []

    def with_structured_output(self, schema):
        outer = self

        class Extractor:
            def invoke(self, messages):
                return outer.facts
        return Extractor()

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(content="Overtime starts after 38 hours a week (clause 28.2).")


def hit(clause):
    return Hit(award="MA000009", clause=clause, parent_clause=clause.split(".")[0], title="t",
               part="p", text=f"text of {clause}", score=0.9)


@pytest.fixture
def fake(monkeypatch):
    def setup(facts, hits=()):
        llm = FakeLLM(facts)
        monkeypatch.setattr(G, "get_llm", lambda: llm)
        monkeypatch.setattr(G, "search", lambda q, award=None: list(hits))
        G.get_graph.cache_clear()
        return llm
    return setup


# ---------- award questions ----------
def test_award_question_goes_through_rag(fake):
    llm = fake(G.Facts(intent="award_question"), [hit("28.2"), hit("28.4")])
    out = G.ask("when does overtime start")
    assert [h.clause for h in out["hits"]] == ["28.2", "28.4"]
    assert "clause 28.2" in out["answer"]
    assert "13 13 94" in out["answer"]                     # disclaimer always attached
    assert "[clause 28.2]" in llm.prompts[0][0].content    # retrieved clauses reach the LLM


def test_no_clauses_found_does_not_call_llm(fake):
    llm = fake(G.Facts(intent="award_question"), [])
    out = G.ask("something the award never mentions")
    assert llm.prompts == []
    assert "couldn't find a clause" in out["answer"]


def test_off_topic_skips_everything(fake):
    llm = fake(G.Facts(intent="off_topic"), [hit("28.2")])
    out = G.ask("who won the cricket")
    assert "hits" not in out and "pay" not in out
    assert llm.prompts == []
    assert "only help with pay" in out["answer"]


# ---------- pay calculations ----------
def test_pay_question_uses_the_calculator(fake):
    llm = fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                       day="sunday", hours=6))
    out = G.ask("Level 2 casual, 6 hours on Sunday, what should I get?")
    assert out["pay"].total == Decimal("284.34")
    assert "Total: $284.34" in out["answer"]
    assert "(clause 11.1)" in out["answer"]                # casual loading line cited
    assert llm.prompts == []                               # the LLM never touches the numbers
    assert "hits" not in out


def test_pay_question_with_missing_facts_asks_the_user(fake):
    fake(G.Facts(intent="pay_calculation", employment="casual", day="sunday"))
    out = G.ask("how much do I get as a casual on Sunday?")
    assert "pay" not in out
    assert "classification level" in out["answer"]
    assert "how many hours" in out["answer"]
    assert "which day" not in out["answer"]                # it already knows the day


def test_calculator_refusal_is_explained(fake):
    # Junior overtime is still refused by the calculator (adult casual overtime is supported).
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="weekday", hours=13, age=18))
    out = G.ask("I'm 18, Level 2 casual, worked 13 hours on Monday")
    assert "pay" not in out

def test_casual_overtime_is_calculated(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="weekday", hours=13))
    out = G.ask("Level 2 casual, worked 13 hours on Monday")
    assert out["pay"].total > 0

# ---------- routing alone ----------
@pytest.mark.parametrize("facts, route", [
    (G.Facts(intent="off_topic"), "off_topic"),
    (G.Facts(intent="award_question", level="Level 2"), "award_rag"),
    (G.Facts(intent="pay_calculation", level="Level 2", employment="casual", day="sunday", hours=6),
     "pay_calculator"),
    (G.Facts(intent="pay_calculation", level="Level 2", employment="casual", day="sunday"),
     "ask_user"),
])
def test_route_after_supervisor(facts, route):
    assert G.route_after_supervisor({"facts": facts}) == route