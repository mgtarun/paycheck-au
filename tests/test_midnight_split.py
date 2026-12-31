"""Shifts that run past midnight into a day with a different rate.

Each side of midnight is paid at its own day's rate. Expected totals are worked out by hand
from Level 2 casual rates: weekday $33.85, Saturday $40.62, Sunday $47.39, public holiday
$67.70, evening loading $2.95 and night loading $4.42 an hour.
"""

from datetime import date, time
from decimal import Decimal

import pytest

from app.pay_calculator import calculate, split_breaks
from app.pay_tool import PayRequest, calculate_pay

THU, FRI, SAT, SUN = (date(2026, 7, d) for d in (9, 10, 11, 12))


def pay(day, on, start, end, hours, breaks=(), employment="casual", **kw):
    t = time.fromisoformat
    return calculate("Level 2", employment, day, Decimal(str(hours)), on, start=t(start),
                     end=t(end), breaks=[(t(s), m) for s, m in breaks], **kw)


@pytest.mark.parametrize("day, on, start, end, hours, total", [
    # Fri 6 x 33.85 + 5 evening x 2.95, then Sat 2 x 40.62
    ("weekday", FRI, "18:00", "02:00", 8, "299.09"),
    # Sat 4 x 40.62, then Sun 1 x 47.39
    ("saturday", SAT, "20:00", "01:00", 5, "209.87"),
    # Sun 2 x 47.39, then Mon 2 x 33.85 + 2 night x 4.42
    ("sunday", SUN, "22:00", "02:00", 4, "171.32"),
    # public holiday Thu 2 x 67.70, then Fri 4 x 33.85 + 4 night x 4.42
    ("public_holiday", THU, "22:00", "04:00", 6, "288.48"),
])
def test_each_side_of_midnight_gets_its_own_rate(day, on, start, end, hours, total):
    r = pay(day, on, start, end, hours)
    assert r.total == Decimal(total)
    assert r.split and r.hours_paid == hours
    assert sum(i.amount for i in r.line_items) == r.total


def test_lines_name_their_day_and_hours():
    lines = {i.label: i.hours for i in pay("weekday", FRI, "18:00", "02:00", 8).line_items}
    assert lines == {
        "Base rate, Friday": 6, "Casual loading, Friday": 6, "Evening loading, Friday": 5,
        "Base rate, Saturday": 2, "Casual loading, Saturday": 2, "Saturday penalty": 2}


@pytest.mark.parametrize("day, on, total", [
    ("weekday", FRI, "217.85"),       # 6 x 33.85 + 5 x 2.95
    ("saturday", SAT, "243.72"),      # 6 x 40.62
])
def test_finishing_exactly_at_midnight_is_one_day(day, on, total):
    r = pay(day, on, "18:00", "00:00", 6)
    assert r.total == Decimal(total) and not r.split


def test_monday_to_thursday_nights_are_not_split():
    r = pay("weekday", THU, "22:00", "02:00", 4)
    assert not r.split and r.total == Decimal("150.14")     # 4 x 33.85 + 2 x 2.95 + 2 x 4.42


# --- breaks ---------------------------------------------------------------------------
def test_break_across_midnight_comes_off_both_days():
    r = pay("weekday", FRI, "18:00", "02:00", 7.5, [("23:45", 30)])
    # Fri 5.75 x 33.85 + 5 x 2.95 = 209.39, then Sat 1.75 x 40.62 = 71.09
    assert r.total == Decimal("280.48")


def test_break_after_midnight_comes_off_the_second_day_only():
    r = pay("weekday", FRI, "18:00", "02:00", 7.5, [("00:30", 30)])
    assert r.total == Decimal("278.78")                     # 217.85 + 1.5 x 40.62


def test_split_breaks():
    assert split_breaks([(1425, 1455)], 0, 1440) == [(time(23, 45), 15)]
    assert split_breaks([(1425, 1455)], 1440, 1560) == [(time(0, 0), 15)]
    assert split_breaks([(1200, 1215)], 1440, 1560) == []


# --- minimum hours: judged on the whole shift, not on each part -------------------------
def test_short_part_is_not_topped_up_to_the_minimum():
    r = pay("saturday", SAT, "20:00", "00:30", 4.5)
    assert r.hours_paid == Decimal("4.5")                   # not 4 + the 2 hour minimum


def test_whole_shift_under_the_minimum_is_refused():
    with pytest.raises(ValueError, match="under the 2 hour minimum"):
        pay("saturday", SAT, "23:30", "00:30", 1)


# --- refused with a reason --------------------------------------------------------------
def test_overtime_across_a_day_change_is_refused():
    with pytest.raises(ValueError, match="Overtime on a shift that changes day"):
        pay("weekday", FRI, "13:00", "02:00", 13)


def test_wrong_date_for_the_day_is_refused():
    with pytest.raises(ValueError, match="is not a Saturday"):
        pay("saturday", THU, "20:00", "01:00", 5)


# --- the tool the graph calls -----------------------------------------------------------
def test_pay_response_covers_both_parts():
    r = calculate_pay(PayRequest(level="Level 2", employment="casual", day="weekday", hours=8,
                                 shift_date=FRI, start_time="18:00", end_time="02:00"))
    assert r.split and r.total == Decimal("299.09") and len(r.lines) == 6
    assert r.sources["after_midnight_penalty_fixed_id"]