"""Safety nets: the calculator must refuse to answer when the data looks wrong.

Each test breaks the (fixture) data on purpose and checks that calculate() raises
a ValueError instead of returning a number it can't trust.
"""

from datetime import date

import pandas as pd
import pytest

from app import pay_calculator
from app.pay_calculator import calculate, exactly_one

ON = date(2026, 7, 1)


def break_penalties(monkeypatch, change):
    """Make the calculator see a damaged penalties table.

    `change` takes the real penalties table and returns a damaged copy.
    Only the penalties table is touched; pay_rates is loaded normally.
    """
    real_load = pay_calculator.load

    def fake_load(name):
        df = real_load(name)
        return change(df.copy()) if name == "penalties" else df

    monkeypatch.setattr(pay_calculator, "load", fake_load)


def is_casual_sunday(df):
    """True for the rows that calculate('...', 'casual', 'sunday', ...) looks at."""
    group = df["clause_description"].fillna("").str.lower()
    desc = df["penalty_description"].fillna("").str.lower().str.strip()
    return group.str.contains("adult casual") & desc.str.startswith("sunday")


# --- exactly_one (line 124) -------------------------------------------------


def test_exactly_one_refuses_zero_rows():
    with pytest.raises(ValueError, match="No row found for the thing"):
        exactly_one(pd.DataFrame({"a": []}), "the thing")


def test_exactly_one_refuses_two_rows():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="2 rows matched the thing"):
        exactly_one(df, "the thing")


def test_two_different_rows_for_one_rate_are_refused(monkeypatch):
    # Duplicate the Level 2 casual Sunday row with a different id and percentage,
    # so drop_duplicates can't remove it. The calculator must not pick one at random.
    def add_conflicting_row(pens):
        mask = is_casual_sunday(pens) & (pens["base_pay_rate_id"] == "BR89892")
        extra = pens[mask].copy()
        extra["penalty_fixed_id"] = 99999
        extra["rate"] = 999
        return pd.concat([pens, extra], ignore_index=True)

    break_penalties(monkeypatch, add_conflicting_row)
    with pytest.raises(ValueError, match="rows matched"):
        calculate("Level 2", "casual", "sunday", 6, ON)


# --- penalty percentage missing or inconsistent (lines 204, 206) ------------


def test_missing_penalty_row_is_refused(monkeypatch):
    # Remove every casual Sunday row. There is no percentage to use.
    break_penalties(monkeypatch, lambda pens: pens[~is_casual_sunday(pens)])
    with pytest.raises(ValueError, match="No row found for casual sunday penalty"):
        calculate("Level 2", "casual", "sunday", 6, ON)


def test_unlinked_rows_with_different_percentages_are_refused(monkeypatch):
    # Unlink the rows (no base_pay_rate_id) and give one a different percentage.
    # The calculator can't tell which is right, so it must refuse.
    def unlink_and_disagree(pens):
        mask = is_casual_sunday(pens)
        pens.loc[mask, "base_pay_rate_id"] = None
        first = pens[mask].index[0]
        pens.loc[first, "rate"] = 999
        return pens

    break_penalties(monkeypatch, unlink_and_disagree)
    with pytest.raises(ValueError, match="Different percentages found"):
        calculate("Level 2", "casual", "sunday", 6, ON)


# --- the FWC cross-check (line 308) -----------------------------------------


def test_rate_that_disagrees_with_the_fwc_is_refused(monkeypatch):
    # Our maths gives $47.39. Pretend the FWC's own figure is $50.00.
    # A mismatch means we picked the wrong rows, so no answer is better than a wrong one.
    def wrong_fwc_value(pens):
        mask = is_casual_sunday(pens) & (pens["base_pay_rate_id"] == "BR89892")
        pens.loc[mask, "penalty_calculated_value"] = 50.00
        return pens

    break_penalties(monkeypatch, wrong_fwc_value)
    with pytest.raises(ValueError, match="doesn't match the FWC"):
        calculate("Level 2", "casual", "sunday", 6, ON)