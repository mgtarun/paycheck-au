"""Property-based tests for the pay calculator, using hypothesis.

Instead of checking specific examples ("Level 2 casual Sunday = $47.39"),
these state rules that must hold for ANY input. Hypothesis then generates
many random inputs and tries hard to find one that breaks a rule. If it finds
one, it shrinks it to the simplest failing example and shows it to you.

Run from the paycheck-au folder:  python -m pytest tests/test_properties.py -v
"""

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from hypothesis import example, given
from hypothesis import strategies as st

from app.pay_calculator import CLASSIFICATIONS, calculate

ON = date(2026, 7, 1)  # same date as the Schedule B tests (uses the fixture data)

LEVELS = list(
    CLASSIFICATIONS
)  # Introductory level, Level 1 ... Level 6 (lowest to highest)
EMPLOYMENTS = ["casual", "full_time", "part_time"]
DAYS_IN_ORDER = [
    "weekday",
    "saturday",
    "sunday",
    "public_holiday",
]  # lowest to highest pay

# Inputs hypothesis will pick from.
levels = st.sampled_from(LEVELS)
employments = st.sampled_from(EMPLOYMENTS)
days = st.sampled_from(DAYS_IN_ORDER)
# Shift lengths from 15 minutes to 12 hours, in steps of 0.01 hours.
hours = st.decimals(min_value=Decimal("0.25"), max_value=Decimal("12"), places=2)


@given(level=levels, employment=employments, day=days, h=hours)
def test_line_items_always_add_up(level, employment, day, h):
    r = calculate(level, employment, day, h, ON)
    assert sum(i.amount for i in r.line_items) == r.total
    assert sum(i.hourly for i in r.line_items) == r.hourly_rate


@example(level="Level 5", employment="full_time", day="weekday", h=Decimal("0.25"))
@given(level=levels, employment=employments, day=days, h=hours)
def test_total_is_hourly_rate_times_paid_hours(level, employment, day, h):
    r = calculate(level, employment, day, h, ON)
    # Payroll rounds half a cent UP. Python's default would round 7.825 to 7.82.
    expected = (r.hourly_rate * r.hours_paid).quantize(Decimal("0.01"), ROUND_HALF_UP)
    assert r.total == expected
    assert r.total > 0


@given(level=levels, employment=employments, day=days, h=hours)
def test_paid_hours_never_less_than_worked(level, employment, day, h):
    r = calculate(level, employment, day, h, ON)
    assert r.hours_paid >= r.hours_worked


@given(level=levels, employment=employments, day=days, h=hours)
def test_never_paid_below_the_base_rate(level, employment, day, h):
    r = calculate(level, employment, day, h, ON)
    assert r.hourly_rate >= r.ordinary_rate


@given(level=levels, employment=employments, h=hours)
def test_later_days_pay_at_least_as_much(level, employment, h):
    """weekday <= Saturday <= Sunday <= public holiday."""
    rates = [calculate(level, employment, d, h, ON).hourly_rate for d in DAYS_IN_ORDER]
    assert rates == sorted(rates)


@given(level=levels, day=days, h=hours)
def test_casual_hourly_rate_at_least_permanent(level, day, h):
    casual = calculate(level, "casual", day, h, ON).hourly_rate
    full_time = calculate(level, "full_time", day, h, ON).hourly_rate
    part_time = calculate(level, "part_time", day, h, ON).hourly_rate
    assert casual >= full_time
    assert full_time == part_time  # same rates in this award (clause 29.2, column 2)


@given(employment=employments, day=days, h=hours)
def test_higher_levels_pay_at_least_as_much(employment, day, h):
    rates = [calculate(lvl, employment, day, h, ON).hourly_rate for lvl in LEVELS]
    assert rates == sorted(rates)


@given(level=levels, employment=employments, day=days, a=hours, b=hours)
def test_more_hours_never_pays_less(level, employment, day, a, b):
    short, long = sorted([a, b])
    assert (
        calculate(level, employment, day, long, ON).total
        >= calculate(level, employment, day, short, ON).total
    )


# --- Junior rates ----------------------------------------------------------------

ages = st.integers(min_value=13, max_value=30)


@given(level=levels, employment=employments, day=days, a=ages, b=ages)
def test_older_never_paid_less(level, employment, day, a, b):
    young, old = sorted([a, b])
    assert (
        calculate(level, employment, day, 6, ON, age=young).hourly_rate
        <= calculate(level, employment, day, 6, ON, age=old).hourly_rate
    )


@given(level=levels, employment=employments, day=days, age=ages, office=st.booleans())
def test_junior_never_paid_more_than_adult(level, employment, day, age, office):
    adult = calculate(level, employment, day, 6, ON)
    junior = calculate(level, employment, day, 6, ON, age=age, junior_office=office)
    assert junior.hourly_rate <= adult.hourly_rate


@given(level=levels, employment=employments, day=days, age=ages, h=hours)
def test_junior_line_items_add_up(level, employment, day, age, h):
    r = calculate(level, employment, day, h, ON, age=age)
    assert sum(i.amount for i in r.line_items) == r.total