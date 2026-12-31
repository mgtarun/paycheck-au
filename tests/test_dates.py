"""Reading dates and finding Victorian public holidays. The LLM is faked.

Level 2 casual rates used below: weekday $33.85, Saturday $40.62, Sunday $47.39,
public holiday $67.70, evening loading $2.95 and night loading $4.42 an hour.
"""
from datetime import date, time
from decimal import Decimal

import pytest

import app.graph as G
from app.dates import VIC_HOLIDAYS, day_type, holiday_name, read_date
from app.pay_calculator import calculate

NYE = date(2026, 12, 31)          # a Thursday


# ---------- reading a date ----------
@pytest.mark.parametrize("text, expected", [
    ("25/12", date(2026, 12, 25)),
    ("5/12", date(2026, 12, 5)),                # day first: 5 December, not 12 May
    ("25/12/26", date(2026, 12, 25)),
    ("25-12-2025", date(2025, 12, 25)),
    ("2026-12-25", date(2026, 12, 25)),
    ("11 December", date(2026, 12, 11)),
    ("11th of Dec 2026", date(2026, 12, 11)),
    ("December 11th, 2026", date(2026, 12, 11)),
    ("Friday 11 December", date(2026, 12, 11)),
    ("on the night of 11 December", date(2026, 12, 11)),
    ("Friday", date(2026, 12, 25)),
    ("last Friday night", date(2026, 12, 25)),
    ("today", NYE),
    ("last night", date(2026, 12, 30)),
    ("Christmas", date(2026, 12, 25)),
    ("xmas day", date(2026, 12, 25)),
    ("Boxing Day", date(2026, 12, 26)),
    ("Good Friday", date(2026, 4, 3)),          # not just any Friday
    ("King’s Birthday", date(2026, 6, 8)),
    ("New Year's Eve", NYE),
    ("New Year's Day", date(2027, 1, 1)),       # tomorrow, not last January
    ("1/1", date(2027, 1, 1)),
    ("1/2", date(2026, 2, 1)),                  # more than 2 weeks away -> the last one
])
def test_read_date(text, expected):
    assert read_date(text, NYE) == expected


@pytest.mark.parametrize("text", [
    None, "", "2 weeks ago", "Friday 2 weeks ago", "last week", "31/2", "12/25", "32 December",
    "11 banana", "24-25 December"])
def test_unclear_dates_are_never_guessed(text):
    assert read_date(text, NYE) is None


# ---------- public holidays ----------
def test_holidays_and_day_types():
    assert holiday_name(date(2026, 12, 25)) == "Christmas Day"
    assert day_type(date(2026, 12, 25)) == "public_holiday"
    assert day_type(date(2026, 12, 26)) == "public_holiday"    # beats Saturday
    assert day_type(date(2026, 12, 27)) == "sunday"            # the gap between the two
    assert day_type(date(2026, 12, 28)) == "public_holiday"    # extra Boxing Day holiday
    assert day_type(date(2026, 12, 11)) == "weekday"


@pytest.mark.parametrize("name, weekday", [
    ("Good Friday", 4), ("Easter Saturday", 5), ("Easter Sunday", 6), ("Easter Monday", 0),
    ("Labour Day", 0), ("King's Birthday", 0), ("Grand Final Friday", 4),
    ("Melbourne Cup Day", 1), ("the extra Boxing Day holiday", None)])
def test_holiday_list_has_no_typos(name, weekday):
    days = [d for d, n in VIC_HOLIDAYS.items() if n == name]
    assert days and all(weekday in (None, d.weekday()) for d in days)


def test_midnight_into_a_holiday_pays_holiday_rates():
    # Thu 31 Dec 8pm to 2am: 4 x 33.85 + 4 evening x 2.95, then New Year's Day 2 x 67.70
    r = calculate("Level 2", "casual", "weekday", 6, NYE, start=time(20), end=time(2))
    assert r.split and r.total == Decimal("282.60")
    assert "New Year's Day" in r.notes[0]


def test_holiday_into_holiday_is_one_piece():
    # Christmas into Boxing Day: 8 x 67.70
    r = calculate("Level 2", "casual", "public_holiday", 8, date(2026, 12, 25),
                  start=time(18), end=time(2))
    assert not r.split and r.total == Decimal("541.60")


def test_wrong_day_for_a_holiday_is_refused():
    with pytest.raises(ValueError, match="Christmas Day"):
        calculate("Level 2", "casual", "weekday", 8, date(2026, 12, 25),
                  start=time(18), end=time(2))


# ---------- in the graph ----------
class FakeLLM:
    def __init__(self, *readings):
        self.readings = list(readings)

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return self.readings.pop(0)


@pytest.fixture
def script(monkeypatch):
    monkeypatch.setattr(G, "today", lambda: NYE)
    G.get_checkpointer.cache_clear()
    G.get_graph.cache_clear()

    def setup(*readings):
        llm = FakeLLM(*readings)
        monkeypatch.setattr(G, "get_llm", lambda: llm)
    yield setup
    G.get_graph.cache_clear()


def facts(**kw):
    return G.Facts(intent="pay_calculation", level="Level 2", employment="casual", **kw)


DAY = {"start_time": "10:00", "end_time": "16:00"}


@pytest.mark.parametrize("said, total, shown", [
    ({"date_said": "25/12"}, "406.20", "Friday 25 December 2026"),
    ({"day_name": "friday", "day": "weekday"}, "406.20", "Christmas Day"),
    ({"date_said": "11 December"}, "203.10", "weekday, Friday 11 December 2026"),
    ({"date_said": "27/12"}, "284.34", "sunday, Sunday 27 December 2026"),
])
def test_the_date_sets_the_rate_and_is_shown(script, said, total, shown):
    script(facts(**said, **DAY))
    out = G.ask("Level 2 casual, 10am to 4pm")
    assert out["pay"].total == Decimal(total)
    assert shown in out["answer"] and "Victorian" in out["answer"]


def test_unclear_date_is_asked_then_used(script):
    script(facts(date_said="2 weeks ago", day_name="friday", day="weekday", **DAY),
           G.Reply(date_said="11/12"))
    first = G.ask("Level 2 casual, Friday 2 weeks ago, 10am to 4pm")
    assert first["needs_input"] and "the date the shift started" in first["answer"]
    second = G.ask("11/12", thread_id=first["thread_id"])
    assert second["pay"].total == Decimal("203.10")
    assert "Friday 11 December 2026" in second["answer"]


def test_unreadable_date_is_the_only_day_question(script):
    script(facts(date_said="31/2", **DAY))
    answer = G.ask("31/2")["answer"]
    assert "the date the shift started" in answer and "which day you worked" not in answer


def test_date_and_day_name_that_disagree(script):
    script(facts(date_said="24/12", day_name="friday", **DAY))     # 24 December is a Thursday
    out = G.ask("Friday 24/12")
    assert out["pay"].total == Decimal("203.10")
    assert "You said Friday, but that date is Thursday 24 December 2026" in out["answer"]


def test_a_holiday_we_do_not_know_is_believed_but_flagged(script):
    script(facts(date_said="11/12", day="public_holiday", **DAY))
    out = G.ask("public holiday 11/12")
    assert out["pay"].total == Decimal("406.20")
    assert "isn't on the Victorian public holiday list" in out["answer"]


def test_no_date_says_holidays_were_not_checked(script):
    script(facts(day="weekday", date_said="a weekday", **DAY))
    out = G.ask("a weekday 10am to 4pm")
    assert out["pay"].total == Decimal("203.10")
    assert "didn't check for a public holiday" in out["answer"]


def test_year_without_a_holiday_list_is_flagged(script):
    script(facts(date_said="31/12/2027", start_time="20:00", end_time="02:00"))
    answer = G.ask("31/12/2027 8pm to 2am")["answer"]
    assert "I don't have the public holidays for 2028" in answer
    assert "usually go up on 1 July" in answer


@pytest.mark.parametrize("reply, kept", [
    ({"day_name": "sunday"}, None),                            # a different day: drop the date
    ({"day_name": "friday", "day": "weekday"}, "11/12"),       # the same day: keep it
    ({"day": "public_holiday"}, "11/12"),
    ({"date_said": "18/12"}, "18/12"),
])
def test_a_reply_can_change_the_date(monkeypatch, reply, kept):
    monkeypatch.setattr(G, "today", lambda: NYE)
    assert G.merge(facts(date_said="11/12"), G.Reply(**reply)).date_said == kept