"""Shift dates and public holidays. Plain code, no LLM.

    read_date("25/12", today)    -> date(2026, 12, 25)   day first, the Australian way
    holiday_name(that date)      -> "Christmas Day"
    day_type(that date)          -> "public_holiday"

Victoria only for now. Each state has its own list.
"""

import re
from datetime import date, timedelta

DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]
COMING_UP = timedelta(days=14)     # "1/1" said on 31 December means tomorrow, not last January

# Copied from the Victorian Government's lists. Add the next year when it is published:
# https://business.vic.gov.au/business-information/public-holidays/victorian-public-holidays-2027
# TODO 2027: add the Friday before the AFL Grand Final once the AFL sets the date.
VIC_HOLIDAYS = {
    date(2025, 1, 1): "New Year's Day",
    date(2025, 1, 27): "Australia Day",
    date(2025, 3, 10): "Labour Day",
    date(2025, 4, 18): "Good Friday",
    date(2025, 4, 19): "Easter Saturday",
    date(2025, 4, 20): "Easter Sunday",
    date(2025, 4, 21): "Easter Monday",
    date(2025, 4, 25): "ANZAC Day",
    date(2025, 6, 9): "King's Birthday",
    date(2025, 9, 26): "Grand Final Friday",
    date(2025, 11, 4): "Melbourne Cup Day",
    date(2025, 12, 25): "Christmas Day",
    date(2025, 12, 26): "Boxing Day",

    date(2026, 1, 1): "New Year's Day",
    date(2026, 1, 26): "Australia Day",
    date(2026, 3, 9): "Labour Day",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 4): "Easter Saturday",
    date(2026, 4, 5): "Easter Sunday",
    date(2026, 4, 6): "Easter Monday",
    date(2026, 4, 25): "ANZAC Day",
    date(2026, 6, 8): "King's Birthday",
    date(2026, 9, 25): "Grand Final Friday",
    date(2026, 11, 3): "Melbourne Cup Day",
    date(2026, 12, 25): "Christmas Day",
    date(2026, 12, 26): "Boxing Day",
    date(2026, 12, 28): "the extra Boxing Day holiday",

    date(2027, 1, 1): "New Year's Day",
    date(2027, 1, 26): "Australia Day",
    date(2027, 3, 8): "Labour Day",
    date(2027, 3, 26): "Good Friday",
    date(2027, 3, 27): "Easter Saturday",
    date(2027, 3, 28): "Easter Sunday",
    date(2027, 3, 29): "Easter Monday",
    date(2027, 4, 25): "ANZAC Day",
    date(2027, 6, 14): "King's Birthday",
    date(2027, 11, 2): "Melbourne Cup Day",
    date(2027, 12, 25): "Christmas Day",
    date(2027, 12, 26): "Boxing Day",
    date(2027, 12, 27): "the extra Christmas Day holiday",
    date(2027, 12, 28): "the extra Boxing Day holiday",
}
YEARS_COVERED = {d.year for d in VIC_HOLIDAYS}

# Not public holidays in Victoria, but people say them instead of a date.
EVES = {"christmas eve": (24, 12), "new years eve": (31, 12)}
# Words that add nothing: "on the night of Friday the 25th"
FILLER = re.compile(r"\b(on|the|of|last|night|evening|morning|afternoon)\b")


def holiday_name(on: date) -> str | None:
    """'Christmas Day' for 25 December, None for an ordinary day."""
    return VIC_HOLIDAYS.get(on)


def day_type(on: date) -> str:
    """Which rate a date gets: 'public_holiday', 'saturday', 'sunday' or 'weekday'."""
    if holiday_name(on):
        return "public_holiday"
    return {5: "saturday", 6: "sunday"}.get(on.weekday(), "weekday")


def show_date(on: date) -> str:
    """'Friday 25 December 2026'. (%-d for no leading zero doesn't work on Windows.)"""
    return f"{on:%A} {on.day} {on:%B %Y}"


def last_named(name: str, today: date) -> date:
    """The most recent day with this name. Today counts."""
    return today - timedelta(days=(today.weekday() - DAY_NAMES.index(name)) % 7)


def make_date(day: int, month: int, year: int | None, today: date) -> date | None:
    """Build a date, or None if it doesn't exist (31/2).

    No year given -> the most recent one, unless the date is coming up in the next 2 weeks.
    """
    years = [year] if year else [today.year + 1, today.year, today.year - 1]
    for y in years:
        try:
            on = date(y, month, day)
        except ValueError:
            continue
        if year or on <= today + COMING_UP:
            return on
    return None


def named_date(text: str, today: date) -> date | None:
    """'boxing day' or 'new years eve' -> its date."""
    if text in EVES:
        return make_date(*EVES[text], None, today)

    def short(name: str) -> str:            # "New Year's Day" and "new years" -> "new year"
        name = re.sub(r"\b(day|holiday|public)\b", "", name.lower().replace("'", ""))
        return " ".join(name.replace("new years", "new year").split())

    found = [d for d, name in VIC_HOLIDAYS.items()
             if short(name) == short(text) and d <= today + COMING_UP]
    return max(found, default=None)


def read_date(text: str | None, today: date) -> date | None:
    """Turn what the user wrote into a date, or None if we can't be sure what they mean.

    Reads: 25/12, 25/12/2026, 25 December, Dec 25th, Friday, yesterday, Boxing Day.
    """
    if not text:
        return None
    said = " ".join(text.lower().replace("’", "'").replace("'", "").replace(",", " ").split())
    said = said.replace("xmas", "christmas")
    if said in ("today", "tonight"):
        return today
    if said in ("yesterday", "last night", "yesterday night"):
        return today - timedelta(days=1)
    if said == "tomorrow":
        return today + timedelta(days=1)

    said = " ".join(FILLER.sub(" ", said).split())
    if on := named_date(said, today):       # before day names: "good friday" is not any Friday
        return on
    if said in DAY_NAMES:
        return last_named(said, today)
    said = " ".join(w for w in said.split() if w not in DAY_NAMES)   # "friday 25 december"

    if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", said):      # 2026-12-25
        return make_date(int(m[3]), int(m[2]), int(m[1]), today)
    if m := re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{4}|\d{2}))?", said):   # 25/12/26
        return make_date(int(m[1]), int(m[2]), full_year(m[3]), today)
    if m := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)? ([a-z]+)(?: (\d{4}))?", said):  # 25th dec
        return make_date(int(m[1]), month_number(m[2]), full_year(m[3]), today)
    if m := re.fullmatch(r"([a-z]+) (\d{1,2})(?:st|nd|rd|th)?(?: (\d{4}))?", said):  # dec 25th
        return make_date(int(m[2]), month_number(m[1]), full_year(m[3]), today)
    return None


def full_year(text: str | None) -> int | None:
    """'26' -> 2026, '2026' -> 2026, None -> None."""
    if not text:
        return None
    return int(text) + 2000 if len(text) == 2 else int(text)


def month_number(word: str) -> int:
    """'december' or 'dec' -> 12. Not a month -> 0, which make_date turns into None."""
    full = {date(2000, n, 1).strftime("%B").lower(): n for n in range(1, 13)}
    short = {name: n for n, name in enumerate(MONTHS, 1)} | {"sept": 9}
    return (full | short).get(word, 0)