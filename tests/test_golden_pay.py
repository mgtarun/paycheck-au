"""Run the pay golden set (evals/golden_pay.jsonl) as tests.

Supported rows must match the award's amounts to the cent. Rows marked
"supported": false are Stage 4b targets: they must still FAIL (xfail, strict).
When 4b makes one pass, pytest reports it as a failure so you remember to flip
"supported" to true in the file.
"""

import json
import re

import pytest

from evals.run_pay_evals import GOLDEN, check, load_golden, shift_hours

ROWS = load_golden()


def param(row):
    marks = []
    if not row["supported"]:
        marks.append(pytest.mark.xfail(strict=True, reason=row.get("note", "Stage 4b")))
    return pytest.param(row, id=row["id"], marks=marks)


@pytest.mark.parametrize("row", [param(r) for r in ROWS])
def test_calculator_matches_the_award(row):
    ok, detail = check(row)
    assert ok, detail


def test_every_row_has_what_it_needs():
    for row in ROWS:
        assert row["source"], f"{row['id']}: no source"
        assert row["working"], f"{row['id']}: no working shown"
        assert re.fullmatch(r"\d+\.\d\d", row["expected_total"]), row["id"]
        assert row["shifts"], row["id"]
        for s in row["shifts"]:
            assert shift_hours(s) > 0, row["id"]


def test_ids_are_unique():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))