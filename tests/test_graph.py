"""Tests for the agent graph in app/graph.py.

No Groq key, models or Qdrant needed: the LLM and search are faked. The pay path
uses the real calculator on the fixture CSVs (tests/conftest.py).
"""
from datetime import date
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage

import app.graph as G
from app.retriever import Hit

from app.verifier import split_claims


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
    # Pin "today" to Wednesday 15 July 2026 (rates from 1 July 2026), so results never
    # depend on the day the tests run.
    monkeypatch.setattr(G, "today", lambda: date(2026, 7, 15))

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

# ---------- shift times (evening and night loadings, clause 29.2) ----------
def casual_weekday(**kw):
    return G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                   day="weekday", **kw)


def test_times_give_hours_and_evening_loading(fake):
    # 5pm to 11pm: 2 ordinary hours, then 4 hours in the 7pm to midnight evening window.
    fake(casual_weekday(start_time="17:00", end_time="23:00"))
    out = G.ask("Level 2 casual, Tuesday 5pm to 11pm, what should I get?")
    assert out["facts"].hours == 6                          # worked out in code, not by the LLM
    assert "17:00 to 23:00, 6 hours" in out["answer"]
    evening = next(l for l in out["pay"].lines if l.label == "Evening loading")
    assert evening.hours == 4
    assert "Evening loading: $2.95/hr x 4 hrs" in out["answer"]   # the loading's own hours, not 6
    assert G.LOADING_HINT not in out["answer"]                    # times already given


def test_night_shift_past_midnight(fake):
    fake(casual_weekday(day_name="monday", start_time="22:00", end_time="02:00"))
    out = G.ask("Level 2 casual, Monday night 10pm to 2am")
    assert out["facts"].hours == 4
    labels = {l.label for l in out["pay"].lines}
    assert {"Evening loading", "Night loading"} <= labels


def test_times_win_over_stated_hours_and_user_is_told(fake):
    fake(casual_weekday(hours=5, start_time="17:00", end_time="23:00"))
    out = G.ask("Level 2 casual, 5 hours, 5pm to 11pm Tuesday")
    assert out["facts"].hours == 6
    assert "rather than 5 hours" in out["answer"]
    assert "unpaid break" in out["answer"]


def test_only_one_time_counts_as_no_times(fake):
    fake(casual_weekday(start_time="17:00"))
    out = G.ask("Level 2 casual, started at 5pm Tuesday")
    assert out["facts"].start_time is None
    assert "pay" not in out
    assert "start and end times" in out["answer"]           # asked for hours or times


def test_invalid_time_is_ignored(fake):
    fake(casual_weekday(hours=6, start_time="5pm", end_time="11pm"))
    out = G.ask("Level 2 casual, 6 hours 5pm to 11pm")
    assert out["facts"].start_time is None
    assert out["facts"].hours == 6


def test_weekday_without_times_gets_loading_hint(fake):
    fake(casual_weekday(hours=6))
    out = G.ask("Level 2 casual, 6 hours on Tuesday")
    assert G.LOADING_HINT in out["answer"]


def test_weekend_without_times_has_no_loading_hint(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="sunday", hours=6))
    out = G.ask("Level 2 casual, 6 hours on Sunday")
    assert G.LOADING_HINT not in out["answer"]
    assert "6 hours" in out["answer"] and "6.0 hours" not in out["answer"]


@pytest.mark.parametrize("value, expected", [
    ("17:00", (17, 0)), ("00:00", (0, 0)), ("23:59", (23, 59)), (" 09:30 ", (9, 30)),
    ("24:00", None), ("5pm", None), ("7:00", None), ("", None), (None, None),
])
def test_parse_time(value, expected):
    t = G.parse_time(value)
    assert (t.hour, t.minute) == expected if expected else t is None


@pytest.mark.parametrize("value, text", [(6.0, "6"), (Decimal("6.50"), "6.5"), (2.3333, "2.33")])
def test_fmt_hours(value, text):
    assert G.fmt_hours(value) == text


# ---------- day names and the real shift date ----------
def test_named_day_sets_day_type(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day_name="sunday", hours=6))
    out = G.ask("Level 2 casual, 6 hours last Sunday")
    assert out["facts"].day == "sunday"
    assert out["pay"].total == Decimal("284.34")


def test_named_day_beats_wrong_day_type(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="weekday", day_name="saturday", hours=6))
    assert G.ask("Saturday shift")["facts"].day == "saturday"


def test_public_holiday_is_kept(fake):
    f = G.resolve_day(G.Facts(intent="pay_calculation", day="public_holiday", day_name="monday"))
    assert f.day == "public_holiday"


@pytest.mark.parametrize("today_, name, expected", [
    (date(2026, 7, 15), "tuesday", date(2026, 7, 14)),     # Wednesday -> yesterday
    (date(2026, 7, 15), "wednesday", date(2026, 7, 15)),   # today counts
    (date(2026, 7, 15), "thursday", date(2026, 7, 9)),     # last week's Thursday
])
def test_shift_date_for_named_day(monkeypatch, today_, name, expected):
    monkeypatch.setattr(G, "today", lambda: today_)
    assert G.shift_date(G.Facts(intent="pay_calculation", day_name=name)) == expected


@pytest.mark.parametrize("today_, expected", [
    (date(2026, 7, 18), date(2026, 7, 17)),   # Saturday -> Friday
    (date(2026, 7, 19), date(2026, 7, 17)),   # Sunday -> Friday
    (date(2026, 7, 15), date(2026, 7, 15)),   # Wednesday -> today
])
def test_weekday_with_times_on_a_weekend_uses_last_weekday(monkeypatch, today_, expected):
    # The bug this fixes: asked on a weekend, the calculator used today and refused
    # every weekday shift that had times.
    monkeypatch.setattr(G, "today", lambda: today_)
    f = G.Facts(intent="pay_calculation", day="weekday", start_time="17:00", end_time="23:00")
    assert G.shift_date(f) == expected


def test_weekday_shift_with_times_works_when_asked_on_sunday(fake, monkeypatch):
    monkeypatch.setattr(G, "today", lambda: date(2026, 7, 19))
    fake(casual_weekday(start_time="17:00", end_time="23:00"))
    out = G.ask("Level 2 casual, weekday 5pm to 11pm")
    assert "pay" in out, out.get("answer")


def test_past_midnight_without_day_name_asks_which_day(fake):
    fake(casual_weekday(start_time="22:00", end_time="02:00"))
    out = G.ask("Level 2 casual, weeknight 10pm to 2am")
    assert "pay" not in out
    assert "which day of the week" in out["answer"]


def test_friday_night_past_midnight_pays_each_day_its_own_rate(fake):
    fake(casual_weekday(day_name="friday", start_time="18:00", end_time="02:00"))
    out = G.ask("Level 2 casual, Friday 6pm to 2am")
    assert out["pay"].total == Decimal("299.09")
    assert "Base rate, Friday" in out["answer"] and "Base rate, Saturday" in out["answer"]
    assert "ordinary rate" not in out["answer"]             # there are two, so don't show one


def test_saturday_night_works_whatever_day_it_is_asked(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="saturday", start_time="20:00", end_time="01:00"))
    assert G.ask("Level 2 casual, Saturday 8pm to 1am")["pay"].total == Decimal("209.87")


def test_finishing_at_midnight_is_still_that_day(fake):
    fake(casual_weekday(start_time="18:00", end_time="00:00"))
    out = G.ask("Level 2 casual, weekday 6pm to midnight")
    assert out["pay"].total == Decimal("217.85")            # and no need to ask which day


def test_public_holiday_past_midnight_asks_for_the_date(fake):
    fake(G.Facts(intent="pay_calculation", level="Level 2", employment="casual",
                 day="public_holiday", start_time="21:00", end_time="02:00"))
    # A day name isn't enough: the next day could be a holiday too, like Boxing Day.
    assert "the date the shift started" in G.ask("public holiday, 9pm to 2am")["answer"]


def test_no_day_info_uses_australian_today(fake):
    assert G.shift_date(G.Facts(intent="pay_calculation")) == date(2026, 7, 15)


def test_weekend_day_uses_the_most_recent_one(fake):
    assert G.shift_date(G.Facts(intent="pay_calculation", day="sunday")) == date(2026, 7, 12)


def test_today_uses_configured_timezone(monkeypatch):
    # 11pm UTC on 30 June is already 1 July in Melbourne, when new rates start.
    from datetime import datetime as real_dt, timezone

    class FakeNow(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 6, 30, 23, 0, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(G, "datetime", FakeNow)
    assert G.today() == date(2026, 7, 1)


HITS = [Hit("MA000009", "28.2", "28", "Overtime", "Part 5", "Overtime is paid at 150%...", 0.9)]


class FakeWriter:
    def __init__(self, text):
        self.text = text
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return type("Reply", (), {"content": self.text})()


def test_writer_is_asked_for_cite_markers(monkeypatch):
    fake = FakeWriter("Overtime is paid at 150% [cite:28.2].")
    monkeypatch.setattr(G, "get_llm", lambda: fake)
    G.answer({"question": "when does overtime start", "hits": HITS})
    assert "[cite:28.2]" in fake.messages[0].content


def test_draft_keeps_markers_and_answer_shows_clauses(monkeypatch):
    monkeypatch.setattr(G, "get_llm", lambda: FakeWriter("Overtime is paid at 150% [cite:28.2]."))
    out = G.answer({"question": "when does overtime start", "hits": HITS})
    assert out["draft"] == "Overtime is paid at 150% [cite:28.2]."
    assert "Overtime is paid at 150% (clause 28.2)." in out["answer"]
    assert "[cite:" not in out["answer"]


def test_the_verifier_can_read_the_draft(monkeypatch):
    monkeypatch.setattr(G, "get_llm", lambda: FakeWriter(
        "Overtime is paid at 150% [cite:28.2]. It starts after 38 hours. [cite:28.1]"))
    out = G.answer({"question": "when does overtime start", "hits": HITS})
    assert [c.cites for c in split_claims(out["draft"])] == [["28.2"], ["28.1"]]


def test_show_citations():
    assert G.show_citations("Two apply [cite:28.2, 29.1].") == "Two apply (clauses 28.2, 29.1)."
    assert G.show_citations("Pay rises. [cite:29.2]") == "Pay rises. (clause 29.2)"
    assert G.show_citations("Nothing here.") == "Nothing here."