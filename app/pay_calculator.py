"""Calculate award pay for one shift from the MAPD CSVs. Pure Python, no LLM.

Scope: Hospitality award (MA000009), ordinary hours, adult and junior employees,
and evening/night loadings (Monday to Friday) when start and end times are given.
Not yet covered: overtime, evening/night loadings for juniors, apprentices,
allowances, managerial and casino gaming staff.

Run:
    python app/pay_calculator.py "Level 2" casual sunday 6
    python app/pay_calculator.py "Level 2" casual sunday 6 --age 18
    python app/pay_calculator.py "Level 2" casual sunday 6 --date 2026-03-01
    python app/pay_calculator.py "Level 2" part_time weekday 4.25 --start 17:00 --end 21:15
Options: --age N (under 21 gets junior rates), --office (junior office employee),
--date YYYY-MM-DD (shift date, default today, so past shifts use the old rates),
--start HH:MM --end HH:MM (needed for evening and night loadings).
"""

import argparse
from dataclasses import dataclass
from datetime import date, time
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

AWARD = "MA000009"
DATA = "data/processed"

# classification_fixed_id for each level in Table 3 (clause 18.1).
# Fill these in from Step 1. Fixed IDs stay the same every year; rates don't.
CLASSIFICATIONS = {
    "Introductory level": 242,
    "Level 1": 243,
    "Level 2": 246,
    "Level 3": 257,
    "Level 4": 268,
    "Level 5": 276,
    "Level 6": 282,
}

# Words that identify the right penalty rows in clause_description and
# penalty_description (checked against the real penalties.csv).
EMPLOYMENT_GROUP = {
    "casual": "adult casual",
    "full_time": "adult full-time and part-time",
    "part_time": "adult full-time and part-time",
}
DAY_PATTERN = {
    "weekday": r"^ordinary hours",
    "saturday": r"^saturday",
    "sunday": r"^sunday",
    "public_holiday": r"^public holiday",
}

# Minimum paid hours per shift, from the award text.
MIN_HOURS = {
    ("casual", "any"): (Decimal(2), "11.3"),
    ("casual", "public_holiday"): (Decimal(2), "29.4(b)"),
    ("full_time", "public_holiday"): (Decimal(4), "29.4(a)"),
    ("part_time", "public_holiday"): (Decimal(4), "29.4(a)"),
}
# Junior rates: % of the adult minimum rate by age (clause 18.4).
JUNIOR_PERCENT = {17: 60, 18: 70, 19: 85, 20: 100}  # Table 5, clause 18.4(a)
JUNIOR_UNDER_17 = 50
JUNIOR_OFFICE_PERCENT = {16: 55, 17: 65, 18: 75, 19: 90, 20: 100}  # Table 6, 18.4(b)
JUNIOR_OFFICE_UNDER_16 = 45
ADULT_AGE = 21  # junior rates stop at 21 (clause 2, "junior employee")

CASUAL_LOADING = Decimal(25)  # percent, clause 11.1
DAY_LABEL = {
    "weekday": "Weekday",
    "saturday": "Saturday penalty",
    "sunday": "Sunday penalty",
    "public_holiday": "Public holiday penalty",
}
MAX_CASUAL_SHIFT = Decimal(12)  # clause 11.2(a); beyond this is overtime

# Evening and night loadings, Monday to Friday only (clause 29.2, Table 14).
# They are fixed dollar amounts per hour or part hour, added on top of the day's
# rate. The MAPD data has no rows for them, so we work them out: 10% and 15% of
# the "standard hourly rate" (the Level 4 adult rate). From 1 July 2026 that gives
# the $2.95 and $4.42 printed in Table 14.
STANDARD_RATE_LEVEL = "Level 4"
EVENING_PERCENT = Decimal(10)  # 7.00 pm to midnight
NIGHT_PERCENT = Decimal(15)  # midnight to 7.00 am
EVENING_FROM = 19 * 60  # minutes after midnight
NIGHT_UNTIL = 7 * 60


@dataclass
class LineItem:
    """One part of the pay, e.g. the base rate or the casual loading."""

    label: str
    percent: Decimal  # share of the ordinary rate, e.g. 25 for casual loading
    hourly: Decimal  # dollars per hour for this part
    amount: Decimal  # dollars for this part over the paid hours
    clause: str  # award clause it comes from
    hours: Decimal | None = None  # hours this part covers, if not all the paid hours


@dataclass
class PayResult:
    level: str
    employment: str
    day: str
    shift_date: date
    rates_from: str  # operative_from of the rates used
    hours_worked: Decimal
    hours_paid: Decimal
    ordinary_rate: Decimal  # hourly rate before penalties (junior rate if under 21)
    adult_rate: Decimal  # adult minimum hourly rate for the level (Table 3)
    age: int | None  # None = adult
    junior_percent: Decimal | None  # e.g. 70 for an 18-year-old; None = adult
    percent: Decimal  # e.g. 175 for casual Sunday
    hourly_rate: Decimal  # ordinary_rate x percent, rounded to cents
    total: Decimal
    notes: list[str]
    line_items: list[LineItem]
    # MAPD record IDs used, so every number can be traced back to its source.
    classification_id: int  # classification_fixed_id in pay_rates.csv
    pay_rate_id: str  # base_pay_rate_id in pay_rates.csv
    penalty_id: int | None  # penalty_fixed_id in penalties.csv (None if unlinked)
    loading_rate_id: str | None = None  # Level 4 base_pay_rate_id behind the loadings


def money(x) -> Decimal:
    """Round to cents, half up, using exact decimal maths."""
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(f"{DATA}/{AWARD}_{name}.csv").drop_duplicates()


def exactly_one(df: pd.DataFrame, what: str) -> pd.Series:
    """Return the only matching row. Fail loudly on 0 or 2+ matches."""
    if len(df) == 0:
        raise ValueError(f"No row found for {what}")
    if len(df) > 1:
        raise ValueError(
            f"{len(df)} rows matched {what}; make the filter stricter:\n"
            f"{df.head(10).to_string()}"
        )
    return df.iloc[0]


def in_force(df: pd.DataFrame, on: date) -> pd.DataFrame:
    """Keep only the rows that applied on this date.

    The CSVs hold several years of rates. For each date, the rates in force are
    the ones with the latest operative_from that is on or before that date.
    """
    started = df[pd.to_datetime(df["operative_from"]).dt.date <= on]
    if started.empty:
        return started
    return started[started["operative_from"] == started["operative_from"].max()]


def ordinary_rate(level: str, on: date) -> tuple[Decimal, str, str]:
    """Minimum hourly rate for an adult at this level on a date.

    Returns (rate, base_pay_rate_id, operative_from).
    """
    if level not in CLASSIFICATIONS:
        raise ValueError(
            f"Unknown level {level!r}. Options: {', '.join(CLASSIFICATIONS)}"
        )
    fixed_id = CLASSIFICATIONS[level]
    if fixed_id is None:
        raise ValueError(
            f"Set CLASSIFICATIONS[{level!r}] to its classification_fixed_id"
        )
    rates = load("pay_rates")
    rows = in_force(rates[rates["classification_fixed_id"] == fixed_id], on)
    row = exactly_one(rows, f"{level} pay rate on {on}")
    # Table 3 rows store a weekly base rate and a calculated hourly rate.
    hourly = (
        row["calculated_rate"]
        if row["base_rate_type"] == "Weekly"
        else row["base_rate"]
    )
    return money(hourly), row["base_pay_rate_id"], str(row["operative_from"])


def penalty_percent(
    employment: str, day: str, base_id: str, on: date
) -> tuple[Decimal, object, int | None]:
    """Percentage of the ordinary rate for this employment type, day and date.

    Returns (percent, FWC calculated dollar value or NaN, penalty_fixed_id or None).
    """
    pens = load("penalties")
    # fillna(""): some real rows have no description; treat them as empty text
    group = pens["clause_description"].fillna("").str.lower()
    desc = pens["penalty_description"].fillna("").str.lower().str.strip()
    rows = pens[
        group.str.contains(EMPLOYMENT_GROUP[employment], regex=False)
        & group.str.contains("penalty", regex=False)
        & ~group.str.contains("overtime|casino|apprentice", regex=True)
        & desc.str.contains(DAY_PATTERN[day], regex=True)
    ]
    rows = in_force(rows, on)
    what = f"{employment} {day} penalty on {on}"

    # Usually there is one row per classification, linked by base_pay_rate_id.
    linked = rows[rows["base_pay_rate_id"] == base_id]
    if len(linked):
        row = exactly_one(linked, what)
        penalty_id = row["penalty_fixed_id"]
        return (
            Decimal(str(row["rate"])),
            row["penalty_calculated_value"],
            int(penalty_id) if pd.notna(penalty_id) else None,
        )

    # Some older rows aren't linked. Their percentage is the same for every
    # level, so use it, but skip the dollar cross-check.
    percents = rows["rate"].dropna().unique()
    if len(percents) == 0:
        raise ValueError(f"No row found for {what}")
    if len(percents) > 1:
        raise ValueError(f"Different percentages found for {what}: {sorted(percents)}")
    return Decimal(str(percents[0])), float("nan"), None


def junior_percent(age: int | None, office: bool) -> tuple[Decimal | None, str]:
    """Percentage of the adult rate for a junior, and the clause it comes from.

    Returns (None, "") for adults (21 and over, or age not given).
    """
    if age is None or age >= ADULT_AGE:
        return None, ""
    if office:
        pct = JUNIOR_OFFICE_UNDER_16 if age < 16 else JUNIOR_OFFICE_PERCENT[age]
        return Decimal(pct), "18.4(b)"
    pct = JUNIOR_UNDER_17 if age < 17 else JUNIOR_PERCENT[age]
    return Decimal(pct), "18.4(a)"


def build_line_items(
    employment: str,
    day: str,
    base: Decimal,
    percent: Decimal,
    hourly: Decimal,
    paid: Decimal,
    total: Decimal,
    base_label: str = "Base rate",
    base_clause: str = "18.1",
) -> list[LineItem]:
    """Split the pay into base rate, casual loading and day penalty.

    The last line takes whatever is left, so the lines always add up exactly
    to the hourly rate and the total, even after rounding to cents.
    """
    loading_pct = CASUAL_LOADING if employment == "casual" else Decimal(0)
    loading_hr = money(base * loading_pct / 100)
    penalty_pct = percent - 100 - loading_pct

    items = [LineItem(base_label, Decimal(100), base, money(base * paid), base_clause)]
    if loading_pct:
        items.append(
            LineItem(
                "Casual loading",
                loading_pct,
                loading_hr,
                money(loading_hr * paid),
                "11.1",
            )
        )
    if penalty_pct:
        items.append(
            LineItem(DAY_LABEL[day], penalty_pct, Decimal(0), Decimal(0), "29.2")
        )

    # Make the last line absorb any rounding difference.
    last = items[-1]
    others = items[:-1]
    last.hourly = hourly - sum((i.hourly for i in others), Decimal(0))
    last.amount = total - sum((i.amount for i in others), Decimal(0))
    return items


def shift_minutes(start: time, end: time) -> int:
    """Length of a shift in minutes. An end at or before the start means past midnight."""
    s = start.hour * 60 + start.minute
    e = end.hour * 60 + end.minute
    return (e - s) % 1440 or 1440


def window_minutes(start: time, end: time) -> tuple[int, int]:
    """Minutes worked in the evening window (7pm to midnight) and the night window
    (midnight to 7am). A shift past midnight counts the time after midnight as night."""
    s = start.hour * 60 + start.minute
    e = s + shift_minutes(start, end)   # can go past 1440 for overnight shifts

    def overlap(a: int, b: int) -> int:
        return max(0, min(e, b) - max(s, a))

    evening = overlap(EVENING_FROM, 1440)   # 7pm to midnight
    night = overlap(0, NIGHT_UNTIL) + overlap(1440, 1440 + NIGHT_UNTIL)
    return evening, night


def part_hours(minutes: int) -> int:
    """Hours to pay a loading for: every hour or part of an hour (clause 29.2)."""
    return -(-minutes // 60)    # 135 minutes gives -(-135 // 60) = -(-3) = 3


def shift_loadings(
    start: time, end: time, on: date
) -> tuple[list[LineItem], list[str], str | None]:
    """Evening and night loading lines for a Monday to Friday shift.

    Returns (line items, notes, base_pay_rate_id of the standard rate used).
    Returns nothing if no time was worked between 7pm and 7am.
    """
    evening_min, night_min = window_minutes(start, end)
    if not (evening_min or night_min):
        return [], [], None

    standard, rate_id, _ = ordinary_rate(STANDARD_RATE_LEVEL, on)
    items: list[LineItem] = []
    notes: list[str] = []
    windows = (
        ("Evening loading", evening_min, EVENING_PERCENT, "7pm and midnight"),
        ("Night loading", night_min, NIGHT_PERCENT, "midnight and 7am"),
    )
    for label, minutes, percent, window in windows:
        if not minutes:
            continue
        per_hour = money(standard * percent / 100)
        hours = Decimal(part_hours(minutes))
        items.append(
            LineItem(label, Decimal(0), per_hour, money(per_hour * hours), "29.2", hours)
        )
        notes.append(
            f"{label}: {minutes} minutes worked between {window}, paid as "
            f"{hours} hours (every hour or part hour, clause 29.2)"
        )
    return items, notes, str(rate_id)


def minimum_hours(employment: str, day: str) -> tuple[Decimal, str] | None:
    return MIN_HOURS.get((employment, day)) or MIN_HOURS.get((employment, "any"))


def calculate(
    level: str,
    employment: str,
    day: str,
    hours,
    on: date | str | None = None,
    *,
    age: int | None = None,
    junior_office: bool = False,
    start: time | None = None,
    end: time | None = None,
) -> PayResult:
    if employment not in EMPLOYMENT_GROUP:
        raise ValueError(f"employment must be one of {', '.join(EMPLOYMENT_GROUP)}")
    if day not in DAY_PATTERN:
        raise ValueError(f"day must be one of {', '.join(DAY_PATTERN)}")
    on = date.fromisoformat(on) if isinstance(on, str) else (on or date.today())
    if age is not None:
        age = int(age)
        if age <= 0:
            raise ValueError("age must be more than 0")
    hours = Decimal(str(hours))
    if hours <= 0:
        raise ValueError("hours must be more than 0")
    if employment == "casual" and hours > MAX_CASUAL_SHIFT:
        raise ValueError(
            "Casual shifts over 12 hours include overtime (clause 11.4), "
            "which v1 doesn't calculate"
        )
    if (start is None) != (end is None):
        raise ValueError("Give both start and end times, or neither")
    if start is not None and end is not None:
        minutes = shift_minutes(start, end)
        if Decimal(minutes) / 60 != hours:
            raise ValueError(
                f"{hours} hours doesn't match {start:%H:%M} to {end:%H:%M} "
                f"({minutes // 60}h{minutes % 60:02d}m)"
            )
        if day == "weekday" and on.weekday() >= 5:
            raise ValueError(f"{on} is a weekend, but day is 'weekday'")
        if end <= start and not (day == "weekday" and on.weekday() <= 3):
            raise ValueError(
                "Shifts past midnight are only supported on Monday to Thursday "
                "nights; after midnight on other days a different day rate applies"
            )

    notes: list[str] = []
    adult, base_id, rates_from = ordinary_rate(level, on)
    percent, fwc_value, penalty_id = penalty_percent(employment, day, base_id, on)

    # Cross-check the ADULT rate against the FWC's own calculated dollar rate.
    # This proves we picked the right rows, even when we then pay a junior rate.
    adult_hourly = money(adult * percent / 100)
    if pd.notna(fwc_value) and money(fwc_value) != adult_hourly:
        raise ValueError(
            f"Our rate ${adult_hourly} doesn't match the FWC's ${money(fwc_value)}"
        )

    # Juniors: round the junior hourly rate to the cent FIRST, then apply the
    # penalty. That's how the award's Schedule B.3 tables are calculated.
    j_pct, j_clause = junior_percent(age, junior_office)
    base = money(adult * j_pct / 100) if j_pct is not None else adult
    hourly = money(base * percent / 100)

    paid = hours
    minimum = minimum_hours(employment, day)
    if minimum and hours < minimum[0]:
        paid = minimum[0]
        notes.append(f"Paid the minimum {minimum[0]} hours (clause {minimum[1]})")

    if j_pct is not None:
        kind = "junior office employee" if junior_office else "junior employee"
        notes.append(
            f"Age {age}: {kind} rate, {j_pct}% of ${adult} (clause {j_clause})"
        )

    # Evening and night loadings: Monday to Friday ordinary days only. On a public
    # holiday the higher public holiday rate applies instead (clause 29.3).
    loading_items: list[LineItem] = []
    loading_rate_id = None
    if start is not None and end is not None and day == "weekday":
        loading_items, loading_notes, loading_rate_id = shift_loadings(start, end, on)
        if loading_items and j_pct is not None:
            raise ValueError(
                "Evening and night loadings for junior employees aren't supported yet"
            )
        notes.extend(loading_notes)

    ordinary_total = money(hourly * paid)
    total = ordinary_total + sum((i.amount for i in loading_items), Decimal(0))
    return PayResult(
        level=level,
        employment=employment,
        day=day,
        shift_date=on,
        rates_from=rates_from,
        hours_worked=hours,
        hours_paid=paid,
        ordinary_rate=base,
        adult_rate=adult,
        age=age,
        junior_percent=j_pct,
        percent=percent,
        hourly_rate=hourly,
        total=total,
        notes=notes,
        line_items=build_line_items(
            employment,
            day,
            base,
            percent,
            hourly,
            paid,
            ordinary_total,
            base_label="Junior base rate" if j_pct is not None else "Base rate",
            base_clause=j_clause or "18.1",
        )
        + loading_items,
        classification_id=CLASSIFICATIONS[level],
        pay_rate_id=str(base_id),
        penalty_id=penalty_id,
        loading_rate_id=loading_rate_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate award pay for one shift.")
    parser.add_argument("level", help='e.g. "Level 2"')
    parser.add_argument("employment", choices=list(EMPLOYMENT_GROUP))
    parser.add_argument("day", choices=list(DAY_PATTERN))
    parser.add_argument("hours", help="hours worked, e.g. 6 or 6.5")
    parser.add_argument("--age", type=int, help="age in years (under 21: junior rates)")
    parser.add_argument("--office", action="store_true", help="junior office employee")
    parser.add_argument("--date", help="shift date YYYY-MM-DD (default: today)")
    parser.add_argument("--start", help="shift start HH:MM (for evening/night loadings)")
    parser.add_argument("--end", help="shift end HH:MM (for evening/night loadings)")
    args = parser.parse_args()

    r = calculate(
        args.level,
        args.employment,
        args.day,
        args.hours,
        args.date,
        age=args.age,
        junior_office=args.office,
        start=time.fromisoformat(args.start) if args.start else None,
        end=time.fromisoformat(args.end) if args.end else None,
    )
    who = f", age {r.age}" if r.age is not None else ""
    print(f"{r.level}, {r.employment}{who}, {r.day}, {r.hours_worked} hours")
    print(f"  Shift date {r.shift_date}, using rates in force from {r.rates_from}")
    for i in r.line_items:
        if i.hours is not None:  # a loading: dollars per hour, for some of the hours
            print(
                f"  {i.label:<24}     ${i.hourly:>6}/hr"
                f"  x {i.hours} = ${i.amount:>8}  (clause {i.clause})"
            )
        else:
            print(
                f"  {i.label:<24}{i.percent:>4}%  ${i.hourly:>6}/hr"
                f"  x {r.hours_paid} = ${i.amount:>8}  (clause {i.clause})"
            )
    if any(i.hours is not None for i in r.line_items):
        print(f"  {'Total':<24}{'':>5}                        = ${r.total:>8}")
    else:
        print(
            f"  {'Total':<24}{r.percent:>4}%  ${r.hourly_rate:>6}/hr"
            f"       = ${r.total:>8}"
        )
    for note in r.notes:
        print(f"  Note: {note}")
    print(
        f"  MAPD records: classification {r.classification_id}, "
        f"pay rate {r.pay_rate_id}, penalty {r.penalty_id}"
    )


if __name__ == "__main__":
    main()