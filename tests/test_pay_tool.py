"""Tests for the typed tool interface in app/pay_tool.py."""

import json
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.pay_calculator import calculate
from app.pay_tool import PayRequest, PayResponse, calculate_pay

ON = date(2026, 7, 1)


def test_gives_the_same_answer_as_the_calculator():
    req = PayRequest(
        level="Level 2", employment="casual", day="sunday", hours=6, shift_date=ON
    )
    res = calculate_pay(req)
    assert (
        res.total
        == calculate("Level 2", "casual", "sunday", 6, ON).total
        == Decimal("284.34")
    )
    assert [line.label for line in res.lines] == [
        "Base rate",
        "Casual loading",
        "Sunday penalty",
    ]
    assert res.sources["base_pay_rate_id"] == "BR89892"


def test_accepts_json_like_an_agent_would_send():
    # An LLM sends JSON text: numbers may arrive as strings, dates as text.
    raw = '{"level": "Level 2", "employment": "casual", "day": "sunday",'
    raw += ' "hours": "6.5", "shift_date": "2026-07-01", "age": 18}'
    res = calculate_pay(PayRequest.model_validate_json(raw))
    assert res.hours_worked == Decimal("6.5")
    assert res.age == 18
    assert res.hourly_rate == Decimal("33.18")


def test_junior_office_flag_is_passed_through():
    req = PayRequest(
        level="Level 2",
        employment="full_time",
        day="weekday",
        hours=8,
        shift_date=ON,
        age=18,
        junior_office=True,
    )
    assert calculate_pay(req).hourly_rate == Decimal("20.31")


@pytest.mark.parametrize(
    "bad",
    [
        {"level": "Level 9"},  # not a real level
        {"level": "level 2"},  # wrong capitalisation
        {"employment": "contractor"},  # not an employment type
        {"day": "sundy"},  # typo
        {"hours": 0},  # must be more than 0
        {"hours": -2},
        {"hours": 25},  # more than a day
        {"hours": "six"},  # not a number
        {"age": 0},
        {"shift_date": "01/07/2026"},  # must be YYYY-MM-DD
        {"surprise": "field"},  # unknown fields are rejected
    ],
)
def test_rejects_bad_input_before_calculating(bad):
    good = {"level": "Level 2", "employment": "casual", "day": "sunday", "hours": 6}
    with pytest.raises(ValidationError):
        PayRequest(**{**good, **bad})


def test_missing_required_fields_are_rejected():
    with pytest.raises(ValidationError):
        PayRequest(level="Level 2", employment="casual")


def test_money_is_serialised_as_exact_strings_not_floats():
    req = PayRequest(
        level="Level 2", employment="casual", day="sunday", hours=6, shift_date=ON
    )
    data = json.loads(calculate_pay(req).model_dump_json())
    assert data["total"] == "284.34"
    assert data["lines"][0]["amount"] == "162.48"


def test_response_round_trips_through_json():
    req = PayRequest(
        level="Level 2", employment="casual", day="sunday", hours=6, shift_date=ON
    )
    res = calculate_pay(req)
    assert PayResponse.model_validate_json(res.model_dump_json()) == res


def test_schema_describes_every_field_for_the_agent():
    schema = PayRequest.model_json_schema()
    assert set(schema["required"]) == {"level", "employment", "day", "hours"}
    for name, field in schema["properties"].items():
        assert field.get("description"), f"{name} has no description"
    assert "Level 2" in schema["properties"]["level"]["enum"]


# --- start and end times (evening and night loadings) -----------------------------

TIMED = {
    "level": "Level 2",
    "employment": "part_time",
    "day": "weekday",
    "hours": "4.25",
    "shift_date": "2026-07-08",
    "start_time": "17:00",
    "end_time": "21:15",
}


def test_times_as_an_agent_would_send_them_pay_the_evening_loading():
    res = calculate_pay(PayRequest.model_validate_json(json.dumps(TIMED)))
    assert res.total == Decimal("123.94")
    loading = [line for line in res.lines if line.hours is not None]
    assert [(line.label, line.hours, line.amount) for line in loading] == [
        ("Evening loading", Decimal("3"), Decimal("8.85"))
    ]
    assert res.sources["loading_base_pay_rate_id"] == "BR89895"


def test_no_loading_source_when_there_is_no_loading():
    req = PayRequest(
        level="Level 2", employment="casual", day="sunday", hours=6, shift_date=ON
    )
    assert "loading_base_pay_rate_id" not in calculate_pay(req).sources


@pytest.mark.parametrize(
    "bad",
    [
        {"end_time": None},  # start without end
        {"start_time": None},  # end without start
        {"hours": "5"},  # hours don't match 17:00 to 21:15
        {"start_time": "25:00"},  # not a time
        {"end_time": "9pm"},  # not 24-hour HH:MM
    ],
)
def test_bad_times_are_rejected(bad):
    with pytest.raises(ValidationError):
        PayRequest(**{**TIMED, **bad})


def test_evening_pay_survives_a_json_round_trip():
    res = calculate_pay(PayRequest(**TIMED))
    assert PayResponse.model_validate_json(res.model_dump_json()) == res


# --- casual overtime ---------------------------------------------------------------

OVERTIME = {
    "level": "Level 2",
    "employment": "casual",
    "day": "saturday",
    "hours": "13",
    "shift_date": "2026-07-04",
}


def test_overtime_comes_back_as_its_own_line_with_hours_and_sources():
    res = calculate_pay(PayRequest.model_validate_json(json.dumps(OVERTIME)))
    assert res.total == Decimal("541.60")
    assert res.hours_paid == 13
    overtime = [line for line in res.lines if line.label.startswith("Overtime")]
    assert [(line.hours, line.hourly, line.percent) for line in overtime] == [
        (Decimal("1"), Decimal("54.16"), Decimal("200"))
    ]
    assert res.sources["overtime_weekend_penalty_fixed_id"] == 5654


def test_overtime_survives_a_json_round_trip():
    res = calculate_pay(PayRequest(**OVERTIME))
    assert PayResponse.model_validate_json(res.model_dump_json()) == res


def test_junior_overtime_is_refused_by_the_calculator():
    with pytest.raises(ValueError, match="junior"):
        calculate_pay(PayRequest(**OVERTIME, age=18))