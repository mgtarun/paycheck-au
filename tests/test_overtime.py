"""Casual overtime (clauses 11.2 and 11.4, Table 13): time past 12 hours in a shift.

Overtime rates are a percentage of the ORDINARY hourly rate (no casual loading on
top). Level 2, from 1 July 2026 (Schedule B.2.4): weekday first 2 hours $40.62,
weekday after 2 hours $54.16, weekends $54.16, public holiday $67.70.
"""

from datetime import date, time
from decimal import Decimal

import pytest

from app import pay_calculator
from app.pay_calculator import calculate

WED = date(2026, 7, 8)
SAT = date(2026, 7, 4)
SUN = date(2026, 7, 5)
PH = date(2026, 12, 25)


def t(text: str) -> time:
    return time.fromisoformat(text)


def overtime_lines(result):
    return [i for i in result.line_items if i.label.startswith("Overtime")]


def break_overtime(monkeypatch, change):
    """Make the calculator see a damaged penalties table (same trick as the safety nets)."""
    real_load = pay_calculator.load

    def fake_load(name):
        df = real_load(name)
        return change(df.copy()) if name == "penalties" else df

    monkeypatch.setattr(pay_calculator, "load", fake_load)


def is_casual_overtime(df):
    group = df["clause_description"].fillna("").str.lower()
    return group.str.startswith("adult casual employees") & group.str.contains("overtime")


# --- the rates match Table 13 / Schedule B.2.4 ---------------------------------------


@pytest.mark.parametrize(
    "day, on, hours, expected",
    [
        ("weekday", WED, 13, [(1, "40.62", 150)]),
        ("weekday", WED, 14, [(2, "40.62", 150)]),
        ("weekday", WED, 15, [(2, "40.62", 150), (1, "54.16", 200)]),
        ("saturday", SAT, 13, [(1, "54.16", 200)]),
        ("sunday", SUN, 14, [(2, "54.16", 200)]),
        ("public_holiday", PH, 13, [(1, "67.70", 250)]),
    ],
)
def test_overtime_rates_match_schedule_b(day, on, hours, expected):
    r = calculate("Level 2", "casual", day, hours, on)
    got = [(i.hours, str(i.hourly), int(i.percent)) for i in overtime_lines(r)]
    assert got == [(Decimal(h), rate, pct) for h, rate, pct in expected]


def test_overtime_is_a_percentage_of_the_ordinary_rate_not_the_casual_rate():
    # Weekend overtime is 200% of $27.08 = $54.16, not 200% of the casual $33.85.
    r = calculate("Level 2", "casual", "sunday", 13, SUN)
    assert overtime_lines(r)[0].hourly == Decimal("54.16")


# --- where overtime starts -----------------------------------------------------------


def test_exactly_12_hours_has_no_overtime():
    r = calculate("Level 2", "casual", "sunday", 12, SUN)
    assert overtime_lines(r) == []
    assert r.total == Decimal("568.68")  # 47.39 x 12


def test_part_hour_of_overtime():
    r = calculate("Level 2", "casual", "sunday", "12.5", SUN)
    assert r.total == Decimal("595.76")  # 47.39 x 12 + 54.16 x 0.5


def test_first_12_hours_are_ordinary_and_hours_paid_is_the_whole_shift():
    r = calculate("Level 2", "casual", "saturday", 13, SAT)
    assert r.hours_paid == 13
    ordinary = [i for i in r.line_items if not i.label.startswith("Overtime")]
    assert {i.hours for i in ordinary} == {Decimal(12)}
    assert r.total == Decimal("541.60")  # 40.62 x 12 + 54.16 x 1


def test_lines_add_up_to_the_total():
    r = calculate("Level 2", "casual", "weekday", 15, WED, start=t("06:00"), end=t("21:00"))
    assert sum(i.amount for i in r.line_items) == r.total


def test_a_note_explains_the_overtime():
    r = calculate("Level 2", "casual", "sunday", 14, SUN)
    assert any("2 hours past 12" in n for n in r.notes)


def test_penalty_ids_are_recorded_for_citations():
    r = calculate("Level 2", "casual", "weekday", 15, WED)
    assert r.overtime_ids == {"weekday_first": 5652, "weekday_after": 5653}


# --- overtime hours get no evening or night loading ------------------------------------


def test_overtime_hours_after_7pm_get_no_evening_loading():
    # 07:00 to 20:00: hour 13 (19:00-20:00) is overtime, so no loading at all.
    r = calculate("Level 2", "casual", "weekday", 13, WED, start=t("07:00"), end=t("20:00"))
    labels = [i.label for i in r.line_items]
    assert "Evening loading" not in labels and "Night loading" not in labels
    assert r.total == Decimal("446.82")  # 33.85 x 12 + 40.62 x 1


def test_ordinary_hours_still_get_their_loading():
    # 06:00 to 21:00: 06:00-07:00 is night (ordinary hours), 19:00-21:00 is overtime.
    r = calculate("Level 2", "casual", "weekday", 15, WED, start=t("06:00"), end=t("21:00"))
    labels = [i.label for i in r.line_items]
    assert "Night loading" in labels and "Evening loading" not in labels
    assert r.total == Decimal("546.02")  # 406.20 + 4.42 + 40.62 x 2 + 54.16


def test_overnight_shift_with_overtime():
    # Wed 13:00 to Thu 02:00: ordinary 13:00-01:00 has 5h evening + 1h night; 01:00-02:00 is overtime.
    r = calculate("Level 2", "casual", "weekday", 13, WED, start=t("13:00"), end=t("02:00"))
    # 33.85 x 12 + 2.95 x 5 + 4.42 x 1 + 40.62 x 1
    assert r.total == Decimal("465.99")


# --- safety nets: refuse instead of guessing -------------------------------------------


def test_overtime_rate_that_disagrees_with_the_fwc_is_refused(monkeypatch):
    def wrong_value(df):
        mask = is_casual_overtime(df) & (df["base_pay_rate_id"] == "BR89892")
        df.loc[mask, "penalty_calculated_value"] = 99.99
        return df

    break_overtime(monkeypatch, wrong_value)
    with pytest.raises(ValueError, match="overtime rate"):
        calculate("Level 2", "casual", "sunday", 13, SUN)


def test_missing_overtime_row_is_refused(monkeypatch):
    break_overtime(monkeypatch, lambda df: df[~is_casual_overtime(df)])
    with pytest.raises(ValueError, match="No row found for casual overtime"):
        calculate("Level 2", "casual", "sunday", 13, SUN)


def test_casino_overtime_rows_are_never_used():
    # The test data holds a casino overtime row for the same pay rate with a
    # different percentage. If it were picked up, this would raise or differ.
    assert calculate("Level 2", "casual", "saturday", 13, SAT).total == Decimal("541.60")


def test_overtime_for_juniors_is_refused_until_the_award_is_checked():
    with pytest.raises(ValueError, match="junior"):
        calculate("Level 2", "casual", "saturday", 13, SAT, age=18)


def test_a_shift_longer_than_a_day_is_refused():
    with pytest.raises(ValueError, match="more than 24"):
        calculate("Level 2", "casual", "sunday", 25, SUN)