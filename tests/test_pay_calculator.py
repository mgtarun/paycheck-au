"""Pay calculator tests, checked against the award's own Schedule B.

Expected rates come from MA000009 Schedule B.2.1 and B.2.3 (rates from 1 July 2026).

Needs real data first:  python ingest/sync_rates.py MA000009
Run from the paycheck-au folder:  python -m pytest -v
"""

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import pytest

from app.pay_calculator import calculate

# Schedule B values below are the rates from 1 July 2026, so test shifts on that date.
# Pinning the date keeps these tests passing after next year's rates are downloaded.
ON = date(2026, 7, 1)

LEVELS = [
    "Introductory level",
    "Level 1",
    "Level 2",
    "Level 3",
    "Level 4",
    "Level 5",
    "Level 6",
]

# Schedule B.2.3: adult casual employees, $ per hour
CASUAL = {
    "weekday": ["32.18", "33.05", "33.85", "34.96", "36.81", "39.13", "40.16"],
    "saturday": ["38.61", "39.66", "40.62", "41.96", "44.18", "46.95", "48.20"],
    "sunday": ["45.05", "46.27", "47.39", "48.95", "51.54", "54.78", "56.23"],
    "public_holiday": ["64.35", "66.10", "67.70", "69.93", "73.63", "78.25", "80.33"],
}
# Schedule B.2.1: adult full-time and part-time employees, $ per hour
FULL_TIME = {
    "weekday": ["25.74", "26.44", "27.08", "27.97", "29.45", "31.30", "32.13"],
    "saturday": ["32.18", "33.05", "33.85", "34.96", "36.81", "39.13", "40.16"],
    "sunday": ["38.61", "39.66", "40.62", "41.96", "44.18", "46.95", "48.20"],
    "public_holiday": ["57.92", "59.49", "60.93", "62.93", "66.26", "70.43", "72.29"],
}


def cases(table, employment):
    for day, rates in table.items():
        for level, rate in zip(LEVELS, rates, strict=True):
            yield level, employment, day, Decimal(rate)


@pytest.mark.parametrize(
    "level, employment, day, expected",
    [
        *cases(CASUAL, "casual"),
        *cases(FULL_TIME, "full_time"),
        *cases(FULL_TIME, "part_time"),
    ],
)
def test_hourly_rate_matches_schedule_b(level, employment, day, expected):
    assert calculate(level, employment, day, 8, ON).hourly_rate == expected


def test_the_example_question():
    # Level 2, casual, Sunday, 6 hours -> $47.39 x 6
    assert calculate("Level 2", "casual", "sunday", 6, ON).total == Decimal("284.34")


def test_casual_minimum_two_hours():
    r = calculate("Level 2", "casual", "weekday", 1, ON)
    assert r.hours_paid == 2
    assert r.total == Decimal("67.70")


def test_full_time_public_holiday_minimum_four_hours():
    r = calculate("Level 2", "full_time", "public_holiday", 3, ON)
    assert r.hours_paid == 4
    assert r.total == Decimal("243.72")


def test_part_hours():
    assert calculate("Level 2", "casual", "sunday", 6.5, ON).total == Decimal("308.04")


@pytest.mark.parametrize(
    "args",
    [
        ("Level 2", "casual", "sunday", 0),  # no hours
        ("Level 2", "casual", "sunday", 13),  # overtime, not supported yet
        ("Level 9", "casual", "sunday", 6),  # unknown level
        ("Level 2", "contractor", "sunday", 6),  # unknown employment type
        ("Level 2", "casual", "funday", 6),  # unknown day
    ],
)
def test_rejects_bad_input(args):
    with pytest.raises(ValueError):
        calculate(*args, ON)


def test_uses_rates_in_force_on_the_shift_date():
    current = calculate("Level 2", "casual", "sunday", 6, ON)
    earlier = calculate("Level 2", "casual", "sunday", 6, date(2026, 6, 30))
    assert current.rates_from == "2026-07-01"
    assert earlier.rates_from < current.rates_from
    assert earlier.hourly_rate < current.hourly_rate


def test_accepts_date_as_text():
    assert calculate("Level 2", "casual", "sunday", 6, "2026-07-01").total == Decimal(
        "284.34"
    )


def test_date_before_any_rates_is_rejected():
    with pytest.raises(ValueError, match="No row found"):
        calculate("Level 2", "casual", "sunday", 6, date(1999, 1, 1))


# --- Line items ------------------------------------------------------------------

ALL_CASES = [
    *cases(CASUAL, "casual"),
    *cases(FULL_TIME, "full_time"),
    *cases(FULL_TIME, "part_time"),
]


@pytest.mark.parametrize("level, employment, day, expected", ALL_CASES)
@pytest.mark.parametrize("hours", [1, 6, 6.5, 7.25])
def test_line_items_add_up_exactly(level, employment, day, expected, hours):
    r = calculate(level, employment, day, hours, ON)
    assert sum(i.hourly for i in r.line_items) == r.hourly_rate
    assert sum(i.amount for i in r.line_items) == r.total
    assert sum(i.percent for i in r.line_items) == r.percent


def test_casual_sunday_breakdown():
    r = calculate("Level 2", "casual", "sunday", 6, ON)
    labels = [(i.label, i.percent, i.hourly, i.amount, i.clause) for i in r.line_items]
    assert labels == [
        ("Base rate", 100, Decimal("27.08"), Decimal("162.48"), "18.1"),
        ("Casual loading", 25, Decimal("6.77"), Decimal("40.62"), "11.1"),
        ("Sunday penalty", 50, Decimal("13.54"), Decimal("81.24"), "29.2"),
    ]


def test_casual_weekday_has_loading_but_no_penalty():
    r = calculate("Level 2", "casual", "weekday", 4, ON)
    assert [i.label for i in r.line_items] == ["Base rate", "Casual loading"]


def test_full_time_weekday_is_base_rate_only():
    r = calculate("Level 2", "full_time", "weekday", 8, ON)
    assert [i.label for i in r.line_items] == ["Base rate"]


@pytest.mark.parametrize("employment", ["full_time", "part_time"])
def test_permanent_staff_get_no_casual_loading(employment):
    r = calculate("Level 2", employment, "sunday", 8, ON)
    assert "Casual loading" not in [i.label for i in r.line_items]


# --- MAPD record IDs -------------------------------------------------------------


def test_returns_mapd_record_ids():
    r = calculate("Level 2", "casual", "sunday", 6, ON)
    assert r.classification_id == 246
    assert r.pay_rate_id == "BR89892"
    assert isinstance(r.penalty_id, int)


# --- Messy real data ---------------------------------------------------------------


def test_ignores_penalty_rows_with_missing_descriptions(monkeypatch):
    """The real penalties.csv has some rows with an empty clause_description.

    They must be skipped, not crash the filter.
    """
    import pandas as pd

    from app import pay_calculator

    real_load = pay_calculator.load

    def load_with_blank_rows(name):
        df = real_load(name)
        if name == "penalties":
            blank = df.iloc[[0]].copy()
            blank["clause_description"] = None
            blank["penalty_description"] = None
            df = pd.concat([df, blank], ignore_index=True)
        return df

    monkeypatch.setattr(pay_calculator, "load", load_with_blank_rows)
    assert calculate("Level 2", "casual", "sunday", 6, ON).total == Decimal("284.34")


# --- Junior rates (clause 18.4, Schedule B.3) ---------------------------------------

# Schedule B.3.2 (full-time/part-time) and B.3.4 (casual), $ per hour.
# For each level: ages under 17, 17, 18, 19, 20; days weekday, Saturday, Sunday, public holiday.
JUNIOR_AGES = [16, 17, 18, 19, 20]  # 16 stands for "under 17 years of age"
JUNIOR_FULL_TIME = {
    "Introductory level": [
        ["12.87", "16.09", "19.31", "28.96"],
        ["15.44", "19.30", "23.16", "34.74"],
        ["18.02", "22.53", "27.03", "40.55"],
        ["21.88", "27.35", "32.82", "49.23"],
        ["25.74", "32.18", "38.61", "57.92"],
    ],
    "Level 1": [
        ["13.22", "16.53", "19.83", "29.75"],
        ["15.86", "19.83", "23.79", "35.69"],
        ["18.51", "23.14", "27.77", "41.65"],
        ["22.47", "28.09", "33.71", "50.56"],
        ["26.44", "33.05", "39.66", "59.49"],
    ],
    "Level 2": [
        ["13.54", "16.93", "20.31", "30.47"],
        ["16.25", "20.31", "24.38", "36.56"],
        ["18.96", "23.70", "28.44", "42.66"],
        ["23.02", "28.78", "34.53", "51.80"],
        ["27.08", "33.85", "40.62", "60.93"],
    ],
    "Level 3": [
        ["13.99", "17.49", "20.99", "31.48"],
        ["16.78", "20.98", "25.17", "37.76"],
        ["19.58", "24.48", "29.37", "44.06"],
        ["23.77", "29.71", "35.66", "53.48"],
        ["27.97", "34.96", "41.96", "62.93"],
    ],
    "Level 4": [
        ["14.73", "18.41", "22.10", "33.14"],
        ["17.67", "22.09", "26.51", "39.76"],
        ["20.62", "25.78", "30.93", "46.40"],
        ["25.03", "31.29", "37.55", "56.32"],
        ["29.45", "36.81", "44.18", "66.26"],
    ],
    "Level 5": [
        ["15.65", "19.56", "23.48", "35.21"],
        ["18.78", "23.48", "28.17", "42.26"],
        ["21.91", "27.39", "32.87", "49.30"],
        ["26.61", "33.26", "39.92", "59.87"],
        ["31.30", "39.13", "46.95", "70.43"],
    ],
}
JUNIOR_CASUAL = {
    "Introductory level": [
        ["16.09", "19.31", "22.52", "32.18"],
        ["19.30", "23.16", "27.02", "38.60"],
        ["22.53", "27.03", "31.54", "45.05"],
        ["27.35", "32.82", "38.29", "54.70"],
        ["32.18", "38.61", "45.05", "64.35"],
    ],
    "Level 1": [
        ["16.53", "19.83", "23.14", "33.05"],
        ["19.83", "23.79", "27.76", "39.65"],
        ["23.14", "27.77", "32.39", "46.28"],
        ["28.09", "33.71", "39.32", "56.18"],
        ["33.05", "39.66", "46.27", "66.10"],
    ],
    "Level 2": [
        ["16.93", "20.31", "23.70", "33.85"],
        ["20.31", "24.38", "28.44", "40.63"],
        ["23.70", "28.44", "33.18", "47.40"],
        ["28.78", "34.53", "40.29", "57.55"],
        ["33.85", "40.62", "47.39", "67.70"],
    ],
    "Level 3": [
        ["17.49", "20.99", "24.48", "34.98"],
        ["20.98", "25.17", "29.37", "41.95"],
        ["24.48", "29.37", "34.27", "48.95"],
        ["29.71", "35.66", "41.60", "59.43"],
        ["34.96", "41.96", "48.95", "69.93"],
    ],
    "Level 4": [
        ["18.41", "22.10", "25.78", "36.83"],
        ["22.09", "26.51", "30.92", "44.18"],
        ["25.78", "30.93", "36.09", "51.55"],
        ["31.29", "37.55", "43.80", "62.58"],
        ["36.81", "44.18", "51.54", "73.63"],
    ],
    "Level 5": [
        ["19.56", "23.48", "27.39", "39.13"],
        ["23.48", "28.17", "32.87", "46.95"],
        ["27.39", "32.87", "38.34", "54.78"],
        ["33.26", "39.92", "46.57", "66.53"],
        ["39.13", "46.95", "54.78", "78.25"],
    ],
}
DAYS = ["weekday", "saturday", "sunday", "public_holiday"]


def junior_cases(table, employment):
    for level, rows in table.items():
        for age, rates in zip(JUNIOR_AGES, rows, strict=True):
            for day, rate in zip(DAYS, rates, strict=True):
                yield level, employment, age, day, Decimal(rate)


@pytest.mark.parametrize(
    "level, employment, age, day, expected",
    [
        *junior_cases(JUNIOR_CASUAL, "casual"),
        *junior_cases(JUNIOR_FULL_TIME, "full_time"),
    ],
)
def test_junior_rate_matches_schedule_b3(level, employment, age, day, expected):
    assert calculate(level, employment, day, 8, ON, age=age).hourly_rate == expected


@pytest.mark.parametrize("age", [None, 21, 25, 60])
def test_21_and_over_or_no_age_gets_adult_rate(age):
    r = calculate("Level 2", "casual", "sunday", 6, ON, age=age)
    assert r.hourly_rate == Decimal("47.39")
    assert r.junior_percent is None
    assert r.line_items[0].label == "Base rate"


@pytest.mark.parametrize(
    "age, office, percent",
    [
        (14, False, 50),
        (16, False, 50),
        (17, False, 60),
        (18, False, 70),
        (19, False, 85),
        (20, False, 100),
        (15, True, 45),
        (16, True, 55),
        (17, True, 65),
        (18, True, 75),
        (19, True, 90),
        (20, True, 100),
    ],
)
def test_junior_percentages(age, office, percent):
    r = calculate(
        "Level 2", "full_time", "weekday", 8, ON, age=age, junior_office=office
    )
    assert r.junior_percent == percent
    assert r.ordinary_rate == (Decimal("27.08") * percent / 100).quantize(
        Decimal("0.01"), ROUND_HALF_UP
    )


def test_junior_office_level_2_age_18():
    # Table 6: 75% of $27.08 = $20.31
    r = calculate("Level 2", "full_time", "weekday", 8, ON, age=18, junior_office=True)
    assert r.ordinary_rate == Decimal("20.31")
    assert r.line_items[0].clause == "18.4(b)"


def test_junior_breakdown_and_note():
    r = calculate("Level 2", "casual", "sunday", 6, ON, age=18)
    assert r.adult_rate == Decimal("27.08")
    assert [(i.label, i.hourly, i.clause) for i in r.line_items] == [
        ("Junior base rate", Decimal("18.96"), "18.4(a)"),
        ("Casual loading", Decimal("4.74"), "11.1"),
        ("Sunday penalty", Decimal("9.48"), "29.2"),
    ]
    assert r.total == Decimal("199.08")
    assert any("70% of $27.08" in n for n in r.notes)


def test_junior_rounding_happens_before_the_penalty():
    # 27.08 x 60% = 16.248 -> 16.25, then x 250% = 40.625 -> 40.63 (Schedule B.3.4).
    # Rounding only once at the end would give 40.62.
    r = calculate("Level 2", "casual", "public_holiday", 5, ON, age=17)
    assert r.hourly_rate == Decimal("40.63")


@pytest.mark.parametrize("age", [0, -3])
def test_rejects_bad_age(age):
    with pytest.raises(ValueError):
        calculate("Level 2", "casual", "sunday", 6, ON, age=age)