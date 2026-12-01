"""The pay calculator as a tool: typed inputs and outputs, checked by Pydantic.

The AI agent (Stage 5) and the API (Stage 7) call the calculator through this
file, never through calculate() directly. That way:
  - bad input (unknown level, 0 hours, a typo) is rejected before any maths runs,
  - the agent gets a JSON schema describing every field, so it knows how to call it,
  - money is returned as exact decimal strings, never floats.

Try it:
    python -m app.pay_tool            # prints the JSON schema the agent will see
"""

import json
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.pay_calculator import CLASSIFICATIONS, DAY_PATTERN, EMPLOYMENT_GROUP, calculate

# The allowed values come from the calculator's own settings, so the two can't drift apart.
Level = Literal[tuple(CLASSIFICATIONS)]  # "Introductory level", "Level 1" ... "Level 6"
Employment = Literal[tuple(EMPLOYMENT_GROUP)]  # "casual", "full_time", "part_time"
Day = Literal[tuple(DAY_PATTERN)]  # "weekday", "saturday", "sunday", "public_holiday"


class PayRequest(BaseModel):
    """What the agent must provide to calculate pay for one shift."""

    model_config = ConfigDict(
        extra="forbid"
    )  # unknown fields are an error, not ignored

    level: Level = Field(
        description="Classification level under the Hospitality award (clause 18.1, Table 3)."
    )
    employment: Employment = Field(description="Type of employment.")
    day: Day = Field(
        description="Day type of the shift. 'weekday' means Monday to Friday, "
        "ordinary hours (7am to 7pm)."
    )
    hours: Decimal = Field(
        gt=0, le=24, description="Hours worked in the shift, e.g. 6 or 6.5."
    )
    shift_date: date | None = Field(
        default=None,
        description="Date of the shift (YYYY-MM-DD). Leave empty for today. "
        "Past dates use the rates that applied at the time.",
    )
    age: int | None = Field(
        default=None,
        ge=1,
        le=120,
        description="Age in years. Under 21 gets junior rates (clause 18.4). "
        "Leave empty for adults.",
    )
    junior_office: bool = Field(
        default=False,
        description="True only for junior clerical/office employees, who use a "
        "different junior table (clause 18.4(b)).",
    )


class PayLine(BaseModel):
    """One part of the pay, e.g. the base rate or the casual loading."""

    label: str
    percent: Decimal = Field(
        description="Share of the ordinary rate, e.g. 25 for casual loading."
    )
    hourly: Decimal = Field(description="Dollars per hour for this part.")
    amount: Decimal = Field(description="Dollars for this part over the paid hours.")
    clause: str = Field(description="Award clause this part comes from.")


class PayResponse(BaseModel):
    """The calculator's answer, ready for the agent to explain and cite."""

    award: str
    level: str
    employment: str
    day: str
    shift_date: date
    rates_from: date = Field(description="Date the rates used came into force.")
    age: int | None
    hours_worked: Decimal
    hours_paid: Decimal = Field(
        description="May exceed hours worked (minimum engagement)."
    )
    hourly_rate: Decimal
    total: Decimal
    lines: list[PayLine]
    notes: list[str]
    sources: dict[str, int | str | None] = Field(
        description="MAPD record IDs the figures came from, for citations."
    )


def calculate_pay(request: PayRequest) -> PayResponse:
    """Run the calculator on a checked request and return a typed response."""
    r = calculate(
        request.level,
        request.employment,
        request.day,
        request.hours,
        request.shift_date,
        age=request.age,
        junior_office=request.junior_office,
    )
    return PayResponse(
        award="MA000009",
        level=r.level,
        employment=r.employment,
        day=r.day,
        shift_date=r.shift_date,
        rates_from=date.fromisoformat(r.rates_from[:10]),
        age=r.age,
        hours_worked=r.hours_worked,
        hours_paid=r.hours_paid,
        hourly_rate=r.hourly_rate,
        total=r.total,
        lines=[
            PayLine(
                label=i.label,
                percent=i.percent,
                hourly=i.hourly,
                amount=i.amount,
                clause=i.clause,
            )
            for i in r.line_items
        ],
        notes=r.notes,
        sources={
            "classification_fixed_id": r.classification_id,
            "base_pay_rate_id": r.pay_rate_id,
            "penalty_fixed_id": r.penalty_id,
        },
    )


if __name__ == "__main__":
    print(json.dumps(PayRequest.model_json_schema(), indent=2))