"""Checks the calculator against the full, real downloaded data.

The other tests use the small frozen copy in tests/fixtures/, which proves the
logic is right. This file checks that the LATEST real data still works with the
code, e.g. after the FWC changes its format or a new year's rates arrive.

Skipped automatically when data/processed/ hasn't been downloaded
(e.g. on GitHub Actions). Run it after each sync_rates.py download:
    python -m pytest tests/test_real_data.py -v
"""

from datetime import date
from pathlib import Path

import pytest

from app import pay_calculator
from app.pay_calculator import CLASSIFICATIONS, calculate

REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "processed"

pytestmark = pytest.mark.skipif(
    not (REAL_DATA / f"{pay_calculator.AWARD}_penalties.csv").exists(),
    reason="real data not downloaded; run ingest/sync_rates.py first",
)


@pytest.fixture(autouse=True)
def use_real_data(use_fixture_data, monkeypatch):
    """Point the calculator at data/processed/ for these tests only.

    Depends on use_fixture_data (from conftest.py) so it runs after it and wins.
    """
    monkeypatch.setattr(pay_calculator, "DATA", str(REAL_DATA))


@pytest.mark.parametrize("level", list(CLASSIFICATIONS))
@pytest.mark.parametrize("employment", ["casual", "full_time", "part_time"])
@pytest.mark.parametrize("day", ["weekday", "saturday", "sunday", "public_holiday"])
def test_every_combination_works_today(level, employment, day):
    """Every level x employment x day gives a sensible answer with today's rates.

    calculate() already cross-checks each rate against the FWC's own value,
    so a wrong row or a changed format makes this fail.
    """
    r = calculate(level, employment, day, 6, date.today())
    assert r.total > 0
    assert sum(i.amount for i in r.line_items) == r.total