"""Pay accuracy on the golden set: does the calculator tool match the award exactly?

    python -m evals.run_pay_evals        # summary table
    python -m evals.run_pay_evals -v     # plus every scenario

The expected amounts in evals/golden_pay.jsonl come from the award (Schedule B,
Table 13, Table 14), never from the calculator. Rows with "supported": false need
features that are not built yet (overtime), so they are expected to miss until then.
"""

import argparse
import json
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

from app.pay_tool import PayRequest, calculate_pay

GOLDEN = Path(__file__).resolve().parent / "golden_pay.jsonl"


def load_golden() -> list[dict]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def shift_hours(shift: dict) -> Decimal:
    """Hours between start and end. An end before the start means past midnight."""
    start = datetime.strptime(shift["start"], "%H:%M")
    end = datetime.strptime(shift["end"], "%H:%M")
    if end <= start:
        end += timedelta(days=1)
    return Decimal((end - start).seconds) / Decimal(3600)


def run_scenario(row: dict) -> tuple[Decimal, Decimal]:
    """Price each shift on its own through the tool. Returns (total, hours_paid).

    Start and end times are passed so evening and night loadings are paid. A later
    stage will replace this with one call that takes all the shifts, so overtime
    across shifts can be priced.
    """
    total, paid = Decimal(0), Decimal(0)
    for s in row["shifts"]:
        result = calculate_pay(
            PayRequest(
                level=row["level"],
                employment=row["employment"],
                day=s["day"],
                hours=shift_hours(s),
                shift_date=date.fromisoformat(s["date"]),
                start_time=time.fromisoformat(s["start"]),
                end_time=time.fromisoformat(s["end"]),
                age=row.get("age"),
                junior_office=row.get("junior_office", False),
            )
        )
        total += result.total
        paid += result.hours_paid
    return total, paid


def check(row: dict) -> tuple[bool, str]:
    """True if the calculator gives the expected total (and hours paid, if given)."""
    try:
        total, paid = run_scenario(row)
    except ValueError as e:
        return False, f"error: {e}"
    want = Decimal(row["expected_total"])
    if total != want:
        return False, f"got {total}, want {want}"
    if "expected_hours_paid" in row and paid != Decimal(row["expected_hours_paid"]):
        return False, f"hours paid {paid}, want {row['expected_hours_paid']}"
    return True, f"{total}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()

    golden = load_golden()
    by_cat = defaultdict(lambda: [0, 0])  # category -> [exact, total]
    ok_supported = n_supported = ok_all = 0
    for row in golden:
        ok, detail = check(row)
        by_cat[row["category"]][1] += 1
        by_cat[row["category"]][0] += ok
        ok_all += ok
        if row["supported"]:
            n_supported += 1
            ok_supported += ok
        if a.verbose:
            tag = "ok  " if ok else ("MISS" if row["supported"] else "todo")
            print(f"{tag} {row['id']:45} {detail}")

    print(f"\n{len(golden)} scenarios, expected amounts from the award\n")
    print("| Set | Exact matches |\n|---|---|")
    print(f"| Supported now | {ok_supported}/{n_supported} |")
    print(f"| All (incl. overtime, not built yet) | {ok_all}/{len(golden)} |")
    print("\n| Category | Exact matches |\n|---|---|")
    for cat, (ok, n) in by_cat.items():
        print(f"| {cat} | {ok}/{n} |")


if __name__ == "__main__":
    main()