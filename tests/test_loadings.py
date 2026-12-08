"""Evening and night loadings (clause 29.2, Table 14): Monday to Friday, paid per
hour or part hour on top of the day's rate. Needs start and end times.

Table 14 (from 1 July 2026): evening 7pm to midnight +$2.95, night midnight to 7am +$4.42.
"""

from datetime import date, time
from decimal import Decimal

import pytest

from app.pay_calculator import calculate, part_hours, window_minutes

ON = date(2026, 7, 8)  # a Wednesday
TUE = date(2026, 7, 7)
FRI = date(2026, 7, 10)
SAT = date(2026, 7, 4)
SUN = date(2026, 7, 5)


def t(text: str) -> time:
    return time.fromisoformat(text)


def loadings(result):
    return {i.label: i for i in result.line_items if i.hours is not None}


# --- the dollar amounts match Table 14 ---------------------------------------------


def test_loadings_match_table_14_from_1_july_2026():
    r = calculate("Level 2", "full_time", "weekday", 6, TUE, start=t("22:00"), end=t("04:00"))
    lines = loadings(r)
    assert lines["Evening loading"].hourly == Decimal("2.95")
    assert lines["Night loading"].hourly == Decimal("4.42")


def test_loadings_are_the_same_for_every_level():
    for level in ("Introductory level", "Level 2", "Level 6"):
        r = calculate(level, "full_time", "weekday", 3, ON, start=t("19:00"), end=t("22:00"))
        assert loadings(r)["Evening loading"].hourly == Decimal("2.95")


def test_loading_in_the_previous_year_is_2_81():
    # Source: an employer association's 2025 wage guide (not the award itself).
    r = calculate(
        "Level 2", "full_time", "weekday", 3, date(2026, 6, 24), start=t("19:00"), end=t("22:00")
    )
    assert loadings(r)["Evening loading"].hourly == Decimal("2.81")


def test_casual_gets_the_same_dollar_loading_on_top_of_125_percent():
    r = calculate("Level 2", "casual", "weekday", 7, ON, start=t("16:00"), end=t("23:00"))
    assert r.hourly_rate == Decimal("33.85")  # 125%, loading is separate
    assert r.total == Decimal("248.75")  # 33.85 x 7 + 2.95 x 4


# --- every hour or part of an hour -------------------------------------------------


@pytest.mark.parametrize(
    "minutes, paid",
    [(1, 1), (30, 1), (59, 1), (60, 1), (61, 2), (135, 3), (180, 3), (300, 5)],
)
def test_part_hours_round_up(minutes, paid):
    assert part_hours(minutes) == paid


def test_part_hour_example_from_the_fair_work_ombudsman():
    # Part-time, 5pm to 9.15pm: 2h15m after 7pm is paid as 3 loading hours.
    r = calculate("Level 2", "part_time", "weekday", "4.25", ON, start=t("17:00"), end=t("21:15"))
    assert loadings(r)["Evening loading"].hours == 3
    assert r.total == Decimal("123.94")  # 27.08 x 4.25 + 2.95 x 3


# --- which minutes fall in which window --------------------------------------------


@pytest.mark.parametrize(
    "start, end, evening, night",
    [
        ("09:00", "17:00", 0, 0),
        ("11:00", "19:00", 0, 0),  # ends exactly at 7pm
        ("17:00", "21:15", 135, 0),
        ("19:00", "00:00", 300, 0),
        ("22:00", "04:00", 120, 240),  # crosses midnight
        ("23:30", "00:30", 30, 30),
        ("00:00", "07:00", 0, 420),
        ("06:00", "08:00", 0, 60),
        ("18:00", "02:00", 300, 120),
    ],
)
def test_window_minutes(start, end, evening, night):
    assert window_minutes(t(start), t(end)) == (evening, night)


# --- who gets them -----------------------------------------------------------------


@pytest.mark.parametrize("day, on", [("saturday", SAT), ("sunday", SUN)])
def test_weekend_shifts_get_no_loading(day, on):
    plain = calculate("Level 2", "casual", day, 6, on)
    late = calculate("Level 2", "casual", day, 6, on, start=t("17:00"), end=t("23:00"))
    assert late.total == plain.total
    assert loadings(late) == {}


def test_public_holiday_rate_beats_the_loading():
    # Clause 29.3(b): where more than one penalty applies, the higher one is paid.
    plain = calculate("Level 2", "full_time", "public_holiday", 4, FRI)
    late = calculate(
        "Level 2", "full_time", "public_holiday", 4, FRI, start=t("17:00"), end=t("21:00")
    )
    assert late.total == plain.total == Decimal("243.72")


def test_friday_evening_gets_the_loading():
    r = calculate("Level 2", "full_time", "weekday", 4, FRI, start=t("18:00"), end=t("22:00"))
    assert loadings(r)["Evening loading"].hours == 3


def test_no_times_means_no_loading_and_the_old_answer():
    assert calculate("Level 2", "casual", "sunday", 6, SUN).total == Decimal("284.34")
    assert loadings(calculate("Level 2", "full_time", "weekday", 8, ON)) == {}


# --- the lines add up --------------------------------------------------------------


def test_lines_add_up_to_the_total_with_loadings():
    r = calculate("Level 3", "casual", "weekday", 6, TUE, start=t("22:00"), end=t("04:00"))
    assert sum(i.amount for i in r.line_items) == r.total
    assert [i.label for i in r.line_items][-2:] == ["Evening loading", "Night loading"]


def test_notes_explain_the_rounding_and_the_source_rate_is_recorded():
    r = calculate("Level 2", "part_time", "weekday", "4.25", ON, start=t("17:00"), end=t("21:15"))
    assert any("135 minutes" in n and "3 hours" in n for n in r.notes)
    assert r.loading_rate_id == "BR89895"  # Level 4, the standard rate


# --- things it must refuse rather than guess ---------------------------------------


def test_hours_must_match_the_times():
    with pytest.raises(ValueError, match="doesn't match"):
        calculate("Level 2", "casual", "weekday", 5, ON, start=t("17:00"), end=t("21:15"))


def test_start_without_end_is_refused():
    with pytest.raises(ValueError, match="both start and end"):
        calculate("Level 2", "casual", "weekday", 4, ON, start=t("17:00"))


def test_shift_past_midnight_on_friday_is_refused():
    # After midnight on Friday it is Saturday, which has a different rate.
    with pytest.raises(ValueError, match="past midnight"):
        calculate("Level 2", "full_time", "weekday", 6, FRI, start=t("22:00"), end=t("04:00"))


@pytest.mark.parametrize("day, on", [("saturday", SAT), ("sunday", SUN), ("public_holiday", ON)])
def test_shift_past_midnight_on_other_day_types_is_refused(day, on):
    with pytest.raises(ValueError, match="past midnight"):
        calculate("Level 2", "full_time", day, 6, on, start=t("22:00"), end=t("04:00"))


def test_weekday_label_on_a_weekend_date_is_refused():
    with pytest.raises(ValueError, match="weekend"):
        calculate("Level 2", "full_time", "weekday", 4, SAT, start=t("09:00"), end=t("13:00"))


def test_loading_for_a_junior_is_refused_until_the_award_is_checked():
    with pytest.raises(ValueError, match="junior"):
        calculate(
            "Level 2", "casual", "weekday", 4, ON, age=18, start=t("17:00"), end=t("21:00")
        )


def test_junior_daytime_shift_with_times_is_fine():
    with_times = calculate(
        "Level 2", "casual", "weekday", 5, ON, age=18, start=t("12:00"), end=t("17:00")
    )
    assert with_times.total == calculate("Level 2", "casual", "weekday", 5, ON, age=18).total