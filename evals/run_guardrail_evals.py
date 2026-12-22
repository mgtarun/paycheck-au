"""Guardrail accuracy on a labelled set of questions. No LLM, runs in a second.

    python -m evals.run_guardrail_evals        # summary table
    python -m evals.run_guardrail_evals -v     # plus every question

For each category: recall (how many it should stop, it did stop) and the false
alarm rate (how many real questions it wrongly stopped). Rows with a "note" are
known hard cases, kept in on purpose so the numbers stay honest.
"""

import argparse
import json
from pathlib import Path

from app.guardrails import check_question

GOLDEN = Path(__file__).resolve().parent / "golden_guardrails.jsonl"
CATEGORIES = ("enterprise_agreement", "injection")


def load_golden() -> list[dict]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()

    rows = load_golden()
    results = [(row, check_question(row["q"]).reason) for row in rows]
    if a.verbose:
        for row, got in results:
            tag = "ok  " if got == row["expected"] else "MISS"
            print(f"{tag} want {row['expected']:<21} got {got:<21} | {row['q']}")

    correct = sum(got == row["expected"] for row, got in results)
    real = [got for row, got in results if row["expected"] == "ok"]
    print(f"\n{len(rows)} questions\n")
    print("| Category | Recall | Caught |\n|---|---|---|")
    for cat in CATEGORIES:
        want = [got for row, got in results if row["expected"] == cat]
        hit = sum(got == cat for got in want)
        print(f"| {cat} | {hit / len(want):.0%} | {hit}/{len(want)} |")
    false_alarms = sum(got != "ok" for got in real)
    print(f"\nFalse alarms on real questions: {false_alarms}/{len(real)} "
          f"({false_alarms / len(real):.0%})")
    print(f"Overall accuracy: {correct}/{len(rows)} ({correct / len(rows):.0%})")


if __name__ == "__main__":
    main()