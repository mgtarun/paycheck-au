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
from datetime import date, time
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.pay_calculator import (
    CLASSIFICATIONS,
    DAY_PATTERN,
    EMPLOYMENT_GROUP,
    MAX_BREAK_MINUTES,
    calculate,
    worked_minutes,
)

# The allowed values come from the calculator's own settings, so the two can't drift apart.
Level = Literal[tuple(CLASSIFICATIONS)]  # "Introductory level", "Level 1" ... "Level 6"
Employment = Literal[tuple(EMPLOYMENT_GROUP)]  # "casual", "full_time", "part_time"
Day = Literal[tuple(DAY_PATTERN)]  # "weekday", "saturday", "sunday", "public_holiday"


class Break(BaseModel):
    """One unpaid break."""

    model_config = ConfigDict(extra="forbid")

    start: time = Field(description="When the break started, 24-hour HH:MM, e.g. 18:00.")
    minutes: int = Field(
        gt=0, le=MAX_BREAK_MINUTES, description="How long it was in minutes, e.g. 15."
    )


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
    start_time: time | None = Field(
        default=None,
        description="Shift start, 24-hour HH:MM, e.g. 17:00. Needed to pay the "
        "evening and night loadings (Monday to Friday, 7pm to 7am, clause 29.2). "
        "Give both start_time and end_time, or neither.",
    )
    end_time: time | None = Field(
        default=None,
        description="Shift end, 24-hour HH:MM, e.g. 21:15. An end before the start "
        "means the shift runs past midnight. If the day rate changes there, each side is "
        "paid at its own rate, so shift_date must be the date the shift STARTED.",
    )
    breaks: list[Break] = Field(
        default_factory=list,
        description="Every UNPAID break in the shift, e.g. "
        '[{"start": "18:00", "minutes": 15}, {"start": "20:00", "minutes": 15}]. '
        "Leave empty if there were none. Never include paid rest breaks. Needs "
        "start_time and end_time, and hours must equal the shift length minus the breaks.",
    )

    @model_validator(mode="after")
    def check_times(self):
        if (self.start_time is None) != (self.end_time is None):
            raise ValueError("Give both start_time and end_time, or neither")
        if self.start_time is not None and self.end_time is not None:
            minutes = worked_minutes(self.start_time, self.end_time, self.break_pairs())
            if Decimal(minutes) / 60 != self.hours:
                off = sum(b.minutes for b in self.breaks)
                unpaid = f" less {off} min of breaks" if off else ""
                raise ValueError(
                    f"hours ({self.hours}) doesn't match {self.start_time:%H:%M} to "
                    f"{self.end_time:%H:%M}{unpaid} ({minutes // 60}h{minutes % 60:02d}m)"
                )
        elif self.breaks:
            raise ValueError("A break needs start_time and end_time")
        return self

    def break_pairs(self) -> list[tuple[time, int]]:
        """The breaks as the (start, minutes) pairs the calculator uses."""
        return [(b.start, b.minutes) for b in self.breaks]


class PayLine(BaseModel):
    """One part of the pay, e.g. the base rate or the casual loading."""

    label: str
    percent: Decimal = Field(
        description="Share of the ordinary rate, e.g. 25 for casual loading."
    )
    hourly: Decimal = Field(description="Dollars per hour for this part.")
    amount: Decimal = Field(description="Dollars for this part over the paid hours.")
    clause: str = Field(description="Award clause this part comes from.")
    hours: Decimal | None = Field(
        default=None,
        description="Hours this part covers, when it isn't all the paid hours "
        "(e.g. the hours that get the evening loading).",
    )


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
    split: bool = Field(
        default=False,
        description="True if the shift was paid in two parts, before and after midnight. "
        "hourly_rate is then for the first part only.",
    )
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
        start=request.start_time,
        end=request.end_time,
        breaks=request.break_pairs(),
    )
    sources: dict[str, int | str | None] = {
        "classification_fixed_id": r.classification_id,
        "base_pay_rate_id": r.pay_rate_id,
        "penalty_fixed_id": r.penalty_id,
    }
    if r.loading_rate_id:  # the Level 4 rate the evening/night loadings come from
        sources["loading_base_pay_rate_id"] = r.loading_rate_id
    if r.split:
        sources["after_midnight_penalty_fixed_id"] = r.after_midnight_penalty_id
    for kind, penalty_id in r.overtime_ids.items():  # one per overtime rate used
        sources[f"overtime_{kind}_penalty_fixed_id"] = penalty_id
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
        split=r.split,
        lines=[
            PayLine(
                label=i.label,
                percent=i.percent,
                hourly=i.hourly,
                amount=i.amount,
                clause=i.clause,
                hours=i.hours,
            )
            for i in r.line_items
        ],
        notes=r.notes,
        sources=sources,
    )


if __name__ == "__main__":
    print(json.dumps(PayRequest.model_json_schema(), indent=2))