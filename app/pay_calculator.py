"""Calculate award pay for one shift from the MAPD CSVs. Pure Python, no LLM.

Scope: Hospitality award (MA000009), ordinary hours, adult and junior employees,
evening/night loadings (Monday to Friday) when start and end times are given,
unpaid breaks, overtime for adult casuals (hours past 12 in a shift), and shifts that
run past midnight into a day with a different rate (split at midnight). Public holidays
after midnight are found from the Victorian list in app/dates.py.
Not yet covered: overtime for full-time, part-time and junior employees, loadings
for juniors, overtime on a shift with unpaid breaks, apprentices, allowances,
managerial and casino gaming staff.

Run:
    python -m app.pay_calculator "Level 2" casual sunday 6
    python -m app.pay_calculator "Level 2" casual sunday 6 --age 18
    python -m app.pay_calculator "Level 2" casual sunday 6 --date 2026-03-01
    python -m app.pay_calculator "Level 2" part_time weekday 4.25 --start 17:00 --end 21:15
Options: --age N (under 21 gets junior rates), --office (junior office employee),
--date YYYY-MM-DD (shift date, default today, so past shifts use the old rates),
--start HH:MM --end HH:MM (needed for evening and night loadings).
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from app.dates import day_type, holiday_name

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
MAX_SHIFT = Decimal(24)

# Casual overtime (clause 11.4, Table 13): time worked past 12 hours in a shift.
# Paid as a percentage of the ORDINARY hourly rate, with no casual loading on top.
# Weekdays: first 2 overtime hours, then the rest. Weekends and public holidays
# have one rate. Adult casuals only for now.
OVERTIME_DESC = {
    "weekday_first": "^monday to friday - first 2 hours",
    "weekday_after": "^monday to friday - after 2 hours",
    "weekend": "^weekends",
    "public_holiday": "^public holiday",
}
OVERTIME_FIRST_HOURS = Decimal(2)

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
MAX_BREAK_MINUTES = 120  # a longer gap is a split shift, which this does not cover

# Unpaid breaks as (start time, minutes) pairs, e.g. [(time(18, 0), 15), (time(20, 0), 15)]
Breaks = Sequence[tuple[time, int]]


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
    # penalty_fixed_id of each overtime rate used, e.g. {"weekday_first": 5652}
    overtime_ids: dict[str, int | None] = field(default_factory=dict)
    # True if the shift was paid in two parts, before and after midnight. day, percent and
    # hourly_rate are then for the first part only; line_items and total cover both.
    split: bool = False
    after_midnight_penalty_id: int | None = None  # penalty_fixed_id of the second part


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
    return pick_percent(rows, base_id, f"{employment} {day} penalty on {on}")


def pick_percent(
    rows: pd.DataFrame, base_id: str, what: str
) -> tuple[Decimal, object, int | None]:
    """From penalty rows already filtered and in force, pick the percentage to use.

    Returns (percent, FWC calculated dollar value or NaN, penalty_fixed_id or None).
    """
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


def overtime_percent(
    kind: str, base_id: str, on: date
) -> tuple[Decimal, object, int | None]:
    """Overtime percentage of the ordinary rate for an adult casual employee.

    `kind` is a key of OVERTIME_DESC. Returns the same triple as penalty_percent.
    """
    pens = load("penalties")
    group = pens["clause_description"].fillna("").str.lower()
    desc = pens["penalty_description"].fillna("").str.lower().str.strip()
    rows = pens[
        group.str.startswith("adult casual employees", na=False)
        & group.str.contains("overtime", regex=False)
        & desc.str.contains(OVERTIME_DESC[kind], regex=True)
    ]
    rows = in_force(rows, on)
    return pick_percent(rows, base_id, f"casual overtime ({kind}) on {on}")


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


def break_range(start: time, end: time, break_start: time, minutes: int) -> tuple[int, int]:
    """Where one unpaid break sits on the shift's timeline, as (break start, break end)
    in minutes after midnight, e.g. 20:00 for 15 min -> (1200, 1215).

    A break after midnight on a night shift goes past 1440, like the shift itself.
    Raises if the break is not fully inside the shift.
    """
    if minutes <= 0:
        raise ValueError("A break must be more than 0 minutes")
    if minutes > MAX_BREAK_MINUTES:
        raise ValueError(
            f"A break of more than {MAX_BREAK_MINUTES} minutes is a split shift, "
            "which isn't supported yet"
        )
    s = start.hour * 60 + start.minute
    e = s + shift_minutes(start, end)
    bs = break_start.hour * 60 + break_start.minute
    if bs < s:
        bs += 1440  # break after midnight
    be = bs + minutes
    if be > e:
        raise ValueError(
            f"The break ({break_start:%H:%M}, {minutes} min) must be inside "
            f"the shift ({start:%H:%M} to {end:%H:%M})"
        )
    return bs, be


def break_ranges(start: time, end: time, breaks: Breaks) -> list[tuple[int, int]]:
    """break_range for every break, in time order. Raises if two breaks overlap,
    because the same minutes would be taken off twice."""
    ranges = sorted(break_range(start, end, bs, minutes) for bs, minutes in breaks)
    for (_, previous_end), (next_start, _) in zip(ranges, ranges[1:]):
        if next_start < previous_end:
            raise ValueError("Two breaks overlap. Check their start times and lengths")
    return ranges


def worked_minutes(start: time, end: time, breaks: Breaks = ()) -> int:
    """Shift length minus every unpaid break."""
    on_break = sum(be - bs for bs, be in break_ranges(start, end, breaks))
    return shift_minutes(start, end) - on_break


def window_minutes(start: time, end: time, breaks: Breaks = ()) -> tuple[int, int]:
    """Minutes worked in the evening window (7pm to midnight) and the night window
    (midnight to 7am). A shift past midnight counts the time after midnight as night.
    Only the part of a break that falls inside a window is taken off that window."""
    s = start.hour * 60 + start.minute
    e = s + shift_minutes(start, end)
    ranges = break_ranges(start, end, breaks)

    def overlap(a: int, b: int) -> int:
        at_work = max(0, min(e, b) - max(s, a))
        on_break = sum(max(0, min(be, b) - max(bs, a)) for bs, be in ranges)
        return at_work - on_break

    evening = overlap(EVENING_FROM, 1440)
    night = overlap(0, NIGHT_UNTIL) + overlap(1440, 1440 + NIGHT_UNTIL)
    return evening, night


def part_hours(minutes: int) -> int:
    """Hours to pay a loading for: every hour or part of an hour (clause 29.2)."""
    return -(-minutes // 60)


def shift_loadings(
    start: time, end: time, on: date, breaks: Breaks = ()
) -> tuple[list[LineItem], list[str], str | None]:
    """Evening and night loading lines for a Monday to Friday shift.

    Returns (line items, notes, base_pay_rate_id of the standard rate used).
    Returns nothing if no time was worked between 7pm and 7am.
    """
    evening_min, night_min = window_minutes(start, end, breaks)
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
            f"{hours} hour{'' if hours == 1 else 's'} (every hour or part hour, clause 29.2)"
        )
    return items, notes, str(rate_id)


def overtime_lines(
    adult: Decimal, day: str, hours: Decimal, base_id: str, on: date
) -> tuple[list[LineItem], dict[str, int | None]]:
    """Pay lines for a casual's overtime hours (Table 13).

    Weekdays split into the first 2 overtime hours and the rest; weekends and
    public holidays have one rate. Each rate is a percentage of the ordinary
    hourly rate and is checked against the FWC's own dollar figure.
    Returns (line items, penalty_fixed_id of each rate used).
    """
    if day == "weekday":
        first = min(hours, OVERTIME_FIRST_HOURS)
        parts = [
            ("weekday_first", "Overtime, first 2 hours", first),
            ("weekday_after", "Overtime, after 2 hours", hours - first),
        ]
    elif day == "public_holiday":
        parts = [("public_holiday", "Overtime, public holiday", hours)]
    else:
        parts = [("weekend", "Overtime, weekend", hours)]

    items: list[LineItem] = []
    ids: dict[str, int | None] = {}
    for kind, label, part_hours_ in parts:
        if part_hours_ <= 0:
            continue
        percent, fwc_value, penalty_id = overtime_percent(kind, base_id, on)
        hourly = money(adult * percent / 100)
        if pd.notna(fwc_value) and money(fwc_value) != hourly:
            raise ValueError(
                f"Our overtime rate ${hourly} doesn't match the FWC's ${money(fwc_value)}"
            )
        items.append(
            LineItem(label, percent, hourly, money(hourly * part_hours_), "11.4", part_hours_)
        )
        ids[kind] = penalty_id
    return items, ids


def minimum_hours(employment: str, day: str) -> tuple[Decimal, str] | None:
    return MIN_HOURS.get((employment, day)) or MIN_HOURS.get((employment, "any"))


def split_breaks(ranges: list[tuple[int, int]], a: int, b: int) -> list[tuple[time, int]]:
    """The parts of the breaks that fall between minute a and minute b, as (start, minutes).
    A break from 23:45 to 00:15 gives 15 minutes to each side of midnight."""
    parts = []
    for bs, be in ranges:
        first, last = max(bs, a), min(be, b)
        if last > first:
            parts.append((time(first % 1440 // 60, first % 60), last - first))
    return parts


def split_at_midnight(
    level: str, employment: str, day: str, after: str, hours: Decimal, on: date,
    start: time, end: time, breaks: Breaks, **options,
) -> PayResult:
    """Pay a shift in two parts, before and after midnight, each at its own day's rate.

    Friday 18:00 to 02:00 becomes Friday 18:00 to 00:00 plus Saturday 00:00 to 02:00.
    """
    if employment == "casual" and hours > MAX_CASUAL_SHIFT:
        raise ValueError("Overtime on a shift that changes day at midnight isn't supported yet")
    # The minimum is for the whole shift (clause 29.4(c)), so check it here, not per part.
    minimum = max((m for d in (day, after) if (m := minimum_hours(employment, d))), default=None)
    if minimum and hours < minimum[0]:
        raise ValueError(
            f"This shift is under the {minimum[0]} hour minimum (clause {minimum[1]}) and "
            "changes day at midnight, which isn't supported yet"
        )

    ranges = break_ranges(start, end, breaks)
    end_minute = 1440 + end.hour * 60 + end.minute
    midnight = time(0)
    pieces = [  # (day, date, start, end, breaks inside this part)
        (day, on, start, midnight, split_breaks(ranges, 0, 1440)),
        (after, on + timedelta(days=1), midnight, end, split_breaks(ranges, 1440, end_minute)),
    ]
    results = []
    for part_day, part_on, s, e, part_breaks in pieces:
        minutes = worked_minutes(s, e, part_breaks)
        if not minutes:  # a break covered this whole part
            continue
        r = calculate(
            level, employment, part_day, Decimal(minutes) / 60, part_on,
            start=s, end=e, breaks=part_breaks, _whole_shift=False, **options,
        )
        name = "public holiday" if part_day == "public_holiday" else f"{part_on:%A}"
        for item in r.line_items:
            if name.lower() not in item.label.lower():  # "Saturday penalty" already says it
                item.label = f"{item.label}, {name}"
            item.hours = item.hours if item.hours is not None else r.hours_paid
        results.append(r)

    whole = results[0]
    if len(results) == 2:
        second = results[1]
        whole.split = True
        whole.hours_worked = hours
        whole.hours_paid += second.hours_paid
        whole.total += second.total
        whole.line_items += second.line_items
        whole.notes += [n for n in second.notes if n not in whole.notes]
        whole.after_midnight_penalty_id = second.penalty_id
        whole.loading_rate_id = whole.loading_rate_id or second.loading_rate_id
        next_day = on + timedelta(days=1)
        holiday = f", {holiday_name(next_day)}" if holiday_name(next_day) else ""
        whole.notes.insert(0, f"The day changed at midnight, so hours before and after it are "
                              f"paid at different rates ({on:%A}, then {next_day:%A}{holiday})")
    return whole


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
    breaks: Breaks = (),
    _whole_shift: bool = True,  # False only for one part of a shift split at midnight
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
    if hours > MAX_SHIFT:
        raise ValueError(f"A shift can't be more than {MAX_SHIFT} hours")
    if (start is None) != (end is None):
        raise ValueError("Give both start and end times, or neither")
    if start is None and breaks:
        raise ValueError("A break needs the shift's start and end times")
    if start is not None and end is not None:
        minutes = worked_minutes(start, end, breaks)
        if Decimal(minutes) / 60 != hours:
            unpaid = f" less {sum(m for _, m in breaks)} min of breaks" if breaks else ""
            raise ValueError(
                f"{hours} hours doesn't match {start:%H:%M} to {end:%H:%M}{unpaid} "
                f"({minutes // 60}h{minutes % 60:02d}m)"
            )
        if day == "weekday" and on.weekday() >= 5:
            raise ValueError(f"{on} is a weekend, but day is 'weekday'")
        # An end at or before the start is past midnight. Exactly 00:00 is the end of the
        # same day, so there is nothing to split.
        if end <= start and end != time(0):
            if day != "public_holiday" and holiday_name(on):
                raise ValueError(f"{on} is a public holiday ({holiday_name(on)}), "
                                 f"but day is '{day}'")
            if day in ("saturday", "sunday") and day != day_type(on):
                raise ValueError(f"{on} is not a {day.title()}. Give the date the shift started")
            after = day_type(on + timedelta(days=1))
            if after != day:  # most Monday to Thursday nights stay in one piece
                return split_at_midnight(
                    level, employment, day, after, hours, on, start, end, breaks,
                    age=age, junior_office=junior_office,
                )

    notes: list[str] = []
    if breaks:
        taken = ", ".join(f"{m} min at {bs:%H:%M}" for bs, m in breaks)
        notes.append(
            f"Unpaid breaks taken off: {taken}. Paid rest breaks don't change your pay "
            "(clause 16)"
        )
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
    minimum = minimum_hours(employment, day) if _whole_shift else None
    if minimum and hours < minimum[0]:
        paid = minimum[0]
        notes.append(f"Paid the minimum {minimum[0]} hours (clause {minimum[1]})")

    if j_pct is not None:
        kind = "junior office employee" if junior_office else "junior employee"
        notes.append(
            f"Age {age}: {kind} rate, {j_pct}% of ${adult} (clause {j_clause})"
        )

    # Casual overtime: time past 12 hours in a shift is paid at overtime rates
    # (clause 11.4). The first 12 hours stay ordinary.
    overtime_hours = Decimal(0)
    overtime_items: list[LineItem] = []
    overtime_ids: dict[str, int | None] = {}
    if employment == "casual" and hours > MAX_CASUAL_SHIFT:
        if j_pct is not None:
            raise ValueError("Overtime for junior employees isn't supported yet")
        if breaks:
            raise ValueError("Overtime with an unpaid break isn't supported yet")
        overtime_hours = hours - MAX_CASUAL_SHIFT
        overtime_items, overtime_ids = overtime_lines(
            adult, day, overtime_hours, base_id, on
        )
        notes.append(
            f"Overtime: {overtime_hours} hours past {MAX_CASUAL_SHIFT} in the shift "
            "(clause 11.4), paid at overtime rates, not the casual rate"
        )
    ordinary_paid = paid - overtime_hours

    # Evening and night loadings: Monday to Friday ordinary days only. On a public
    # holiday the higher public holiday rate applies instead (clause 29.3).
    # Overtime hours get the overtime rate and no loading, so only the ordinary
    # hours (the first 12 of the shift) are checked against the 7pm-7am windows.
    loading_items: list[LineItem] = []
    loading_rate_id = None
    if start is not None and end is not None and day == "weekday":
        loading_end = end
        if overtime_hours:
            ordinary_end = (start.hour * 60 + start.minute + int(ordinary_paid * 60)) % 1440
            loading_end = time(ordinary_end // 60, ordinary_end % 60)
        loading_items, loading_notes, loading_rate_id = shift_loadings(
            start, loading_end, on, breaks
        )
        if loading_items and j_pct is not None:
            raise ValueError(
                "Evening and night loadings for junior employees aren't supported yet"
            )
        notes.extend(loading_notes)

    ordinary_total = money(hourly * ordinary_paid)
    extras = loading_items + overtime_items
    total = ordinary_total + sum((i.amount for i in extras), Decimal(0))
    ordinary_items = build_line_items(
        employment,
        day,
        base,
        percent,
        hourly,
        ordinary_paid,
        ordinary_total,
        base_label="Junior base rate" if j_pct is not None else "Base rate",
        base_clause=j_clause or "18.1",
    )
    if overtime_hours:  # these lines now cover only the first 12 hours
        for item in ordinary_items:
            item.hours = ordinary_paid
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
        line_items=ordinary_items + extras,
        classification_id=CLASSIFICATIONS[level],
        pay_rate_id=str(base_id),
        penalty_id=penalty_id,
        loading_rate_id=loading_rate_id,
        overtime_ids=overtime_ids,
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
        pct = f"{i.percent:>4}%" if i.percent else "     "  # loadings have no percent
        hrs = i.hours if i.hours is not None else r.hours_paid
        print(
            f"  {i.label:<26}{pct}  ${i.hourly:>6}/hr"
            f"  x {hrs} = ${i.amount:>8}  (clause {i.clause})"
        )
    if any(i.hours is not None for i in r.line_items):
        print(f"  {'Total':<26}{'':>5}                        = ${r.total:>8}")
    else:
        print(
            f"  {'Total':<26}{r.percent:>4}%  ${r.hourly_rate:>6}/hr"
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