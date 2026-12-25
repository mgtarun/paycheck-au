"""Unpaid breaks (clause 16): all of them come off the hours worked, but only the part of
a break inside the evening or night window comes off that loading.

One break and part breaks (15 + 15) use the same code: a list of (start, minutes).
Paid rest breaks don't change pay, so they are never entered.
"""

from datetime import date, time
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.pay_calculator import break_ranges, calculate, window_minutes, worked_minutes
from app.pay_tool import PayRequest, calculate_pay

WED = date(2026, 7, 8)


def t(text: str) -> time:
    return time.fromisoformat(text)


def pairs(*breaks):
    return [(t(start), minutes) for start, minutes in breaks]


def evening_hours(result):
    return next(i.hours for i in result.line_items if i.label == "Evening loading")


# --- minutes: total worked, and evening/night windows --------------------------------
@pytest.mark.parametrize("start, end, breaks, worked, evening, night", [
    ("17:00", "23:00", [], 360, 240, 0),                              # no break
    ("17:00", "23:00", [("18:00", 30)], 330, 240, 0),                 # before 7pm
    ("17:00", "23:00", [("20:00", 30)], 330, 210, 0),                 # after 7pm
    ("17:00", "23:00", [("18:45", 30)], 330, 225, 0),                 # crosses 7pm
    ("17:00", "23:00", [("18:00", 15), ("20:00", 15)], 330, 225, 0),  # part breaks, one each side
    ("17:00", "23:00", [("20:00", 15), ("18:00", 15)], 330, 225, 0),  # order doesn't matter
    ("17:00", "23:00", [("18:50", 30), ("21:00", 15)], 315, 205, 0),  # one crosses, one after
    ("17:00", "23:00", [("20:00", 15), ("20:15", 15)], 330, 210, 0),  # back to back is fine
    ("22:00", "04:00", [("23:45", 30)], 330, 105, 225),               # crosses midnight
    ("22:00", "04:00", [("23:00", 15), ("01:00", 15)], 330, 105, 225),  # one each side of midnight
    ("09:00", "15:00", [("12:00", 30)], 330, 0, 0),                   # daytime
])
def test_minutes(start, end, breaks, worked, evening, night):
    assert worked_minutes(t(start), t(end), pairs(*breaks)) == worked
    assert window_minutes(t(start), t(end), pairs(*breaks)) == (evening, night)


def test_ranges_are_minutes_after_midnight():
    assert break_ranges(t("17:00"), t("23:00"), pairs(("18:00", 15), ("20:00", 15))) == [
        (1080, 1095), (1200, 1215)]


# --- validation ----------------------------------------------------------------------
@pytest.mark.parametrize("breaks, message", [
    ([("16:30", 30)], "inside the shift"),                  # starts before the shift
    ([("22:45", 30)], "inside the shift"),                  # ends after the shift
    ([("18:00", 15), ("22:50", 15)], "inside the shift"),   # only the second is wrong
    ([("18:00", 30), ("18:15", 15)], "overlap"),
    ([("18:15", 15), ("18:00", 30)], "overlap"),            # same, entered out of order
    ([("20:00", 0)], "more than 0"),
    ([("20:00", 150)], "split shift"),
])
def test_bad_breaks(breaks, message):
    with pytest.raises(ValueError, match=message):
        worked_minutes(t("17:00"), t("23:00"), pairs(*breaks))


# --- pay -----------------------------------------------------------------------------
def test_part_breaks_pay():
    r = calculate("Level 2", "casual", "weekday", Decimal("5.5"), WED, start=t("17:00"),
                  end=t("23:00"), breaks=pairs(("18:00", 15), ("20:00", 15)))
    assert r.hours_paid == Decimal("5.5")
    assert evening_hours(r) == 4                  # 225 min, part hour rounds up
    assert r.total == Decimal("197.98")           # 33.85 x 5.5 = 186.18, plus 2.95 x 4 = 11.80
    assert any("15 min at 18:00, 15 min at 20:00" in n for n in r.notes)


def test_two_part_breaks_pay_the_same_as_one_break_in_the_same_window():
    def total(*breaks):
        return calculate("Level 2", "casual", "weekday", Decimal("5.5"), WED, start=t("17:00"),
                         end=t("23:00"), breaks=pairs(*breaks)).total
    assert total(("20:00", 15), ("21:00", 15)) == total(("20:00", 30))


def test_an_hour_of_evening_breaks_drops_a_loading_hour():
    r = calculate("Level 2", "casual", "weekday", 5, WED, start=t("17:00"), end=t("23:00"),
                  breaks=pairs(("20:00", 30), ("21:30", 30)))
    assert evening_hours(r) == 3                  # 240 - 60 = 180 min


def test_hours_must_match_shift_minus_breaks():
    with pytest.raises(ValueError, match="less 30 min of breaks"):
        calculate("Level 2", "casual", "weekday", 6, WED, start=t("17:00"), end=t("23:00"),
                  breaks=pairs(("18:00", 15), ("20:00", 15)))


def test_break_without_times_is_rejected():
    with pytest.raises(ValueError, match="start and end times"):
        calculate("Level 2", "casual", "sunday", Decimal("5.5"), WED,
                  breaks=pairs(("12:00", 30)))


def test_break_with_overtime_not_supported_yet():
    with pytest.raises(ValueError, match="Overtime with an unpaid break"):
        calculate("Level 2", "casual", "saturday", Decimal("12.5"), date(2026, 7, 4),
                  start=t("08:00"), end=t("21:00"), breaks=pairs(("12:00", 30)))


# --- the tool the graph calls: breaks arrive as JSON -----------------------------------
def request(**kw):
    base = dict(level="Level 2", employment="casual", day="weekday", hours="5.5",
                shift_date="2026-07-08", start_time="17:00", end_time="23:00")
    return PayRequest(**{**base, **kw})


def test_pay_request_takes_json_breaks():
    resp = calculate_pay(request(breaks=[{"start": "18:00", "minutes": 15},
                                         {"start": "20:00", "minutes": 15}]))
    assert resp.total == Decimal("197.98")


def test_pay_request_without_breaks_still_works():
    assert calculate_pay(request(hours="6")).total == Decimal("214.90")


@pytest.mark.parametrize("kw", [
    dict(breaks=[{"start": "20:00", "minutes": 0}]),
    dict(breaks=[{"start": "18:00", "minutes": 30}, {"start": "18:15", "minutes": 15}]),
    dict(breaks=[{"start": "20:00", "minutes": 30}], start_time=None, end_time=None),
    dict(breaks=[{"start": "20:00", "minutes": 30}], hours="6"),
])
def test_pay_request_rejects_bad_breaks(kw):
    with pytest.raises(ValidationError):
        request(**kw)