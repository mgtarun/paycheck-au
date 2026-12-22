"""Verifier: claim splitting, citation checks with a fake judge, and the dollar check."""

from dataclasses import dataclass
from datetime import date

import pytest

from app.pay_tool import PayRequest, calculate_pay
from app.verifier import (
    check_numbers,
    clause_matches,
    split_claims,
    summarise,
    verify,
)


@dataclass
class FakeHit:
    clause: str
    text: str
    parent_clause: str = ""

    def __post_init__(self):
        self.parent_clause = self.parent_clause or self.clause.split(".")[0]


HITS = [
    FakeHit("28.2", "Overtime is paid at 150% for the first two hours and 200% after that."),
    FakeHit("29.2", "Work between 7.00 pm and midnight Monday to Friday attracts an extra $2.95 per hour."),
    FakeHit("16.1", "An employee must be given an unpaid meal break of 30 minutes after 5 hours."),
]


class FakeJudge:
    """Supports a claim if every keyword it was given appears in the clause text."""

    def __init__(self, keywords: dict[str, str]):
        self.keywords = keywords  # claim fragment -> word that must be in the clause
        self.calls: list[tuple[str, str]] = []

    def __call__(self, claim: str, clause_text: str) -> bool:
        self.calls.append((claim, clause_text))
        return any(frag in claim and word in clause_text for frag, word in self.keywords.items())


@pytest.fixture
def pay():
    return calculate_pay(
        PayRequest(level="Level 2", employment="casual", day="sunday", hours=6,
                   shift_date=date(2026, 7, 1))
    )


# --- splitting ---------------------------------------------------------------------


def test_one_claim_per_sentence_with_its_citations():
    claims = split_claims(
        "Overtime starts after your ordinary hours [cite:28.2]. "
        "You get a meal break after 5 hours [cite:16.1]."
    )
    assert [(c.text, c.cites) for c in claims] == [
        ("Overtime starts after your ordinary hours.", ["28.2"]),
        ("You get a meal break after 5 hours.", ["16.1"]),
    ]


def test_citation_after_the_full_stop_joins_the_sentence_before():
    claims = split_claims("Overtime is paid at 150%. [cite:28.2]")
    assert [(c.text, c.cites) for c in claims] == [("Overtime is paid at 150%.", ["28.2"])]


def test_several_citations_and_clause_prefix():
    claims = split_claims("Evening work gets a loading [cite:29.2, 28.2][cite:clause 16.1].")
    assert claims[0].cites == ["29.2", "28.2", "16.1"]


def test_bullets_are_claims_and_list_intros_are_skipped():
    claims = split_claims("Here is what applies:\n* Overtime is 150% [cite:28.2]\n- Meal break [cite:16.1]")
    assert [c.text for c in claims] == ["Overtime is 150%", "Meal break"]


def test_clause_numbers_with_dots_do_not_split_sentences():
    claims = split_claims("See clause 28.2 for the rule [cite:28.2].")
    assert len(claims) == 1


def test_uncited_sentence_is_still_a_claim():
    assert split_claims("You are owed more.")[0].cites == []


# --- matching a citation to a retrieved clause ----------------------------------------


@pytest.mark.parametrize(
    "cited, clause, parent, expected",
    [
        ("28.2", "28.2", "28", True),
        ("28", "28.2", "28", True),  # cite the parent clause
        ("28.2(a)", "28.2", "28", True),  # subclause inside the chunk
        ("28.2", "28.2(b)", "28", True),
        ("28.2", "28.21", "28", False),  # not the same clause
        ("2", "28.2", "28", False),
        ("29.2", "28.2", "28", False),
        ("", "28.2", "28", False),
    ],
)
def test_clause_matches(cited, clause, parent, expected):
    assert clause_matches(cited, FakeHit(clause, "", parent)) is expected


# --- citation checks ------------------------------------------------------------------


def test_supported_claims_pass():
    judge = FakeJudge({"Overtime": "150%", "meal break": "meal break"})
    r = verify(
        "Overtime is paid at 150% for two hours [cite:28.2]. "
        "You get a meal break after 5 hours [cite:16.1].",
        HITS, judge=judge,
    )
    assert r.ok and len(r.supported) == 2 and not r.unsupported


def test_claim_the_judge_rejects_is_unsupported():
    r = verify("Overtime is paid at 300% [cite:28.2].", HITS, judge=FakeJudge({}))
    assert not r.ok
    assert r.unsupported[0].reason == "clause 28.2 does not support it"


def test_citing_a_clause_that_was_not_retrieved_fails_without_asking_the_judge():
    judge = FakeJudge({"Overtime": "150%"})
    r = verify("Overtime is paid at 150% [cite:41.1].", HITS, judge=judge)
    assert "41.1 was not among the retrieved clauses" in r.unsupported[0].reason
    assert judge.calls == []  # saves an LLM call


def test_claim_without_a_citation_is_unsupported():
    r = verify("Overtime is paid at 150%.", HITS, judge=FakeJudge({"Overtime": "150%"}))
    assert r.unsupported[0].reason == "no citation"


def test_one_good_citation_out_of_two_is_enough():
    judge = FakeJudge({"Overtime": "150%"})
    r = verify("Overtime is paid at 150% [cite:16.1, 28.2].", HITS, judge=judge)
    assert r.ok


def test_judge_sees_the_claim_without_citation_markers():
    judge = FakeJudge({"Overtime": "150%"})
    verify("Overtime is paid at 150% [cite:28.2].", HITS, judge=judge)
    assert judge.calls[0][0] == "Overtime is paid at 150%."


# --- dollar figures -------------------------------------------------------------------


def test_figures_copied_from_the_calculator_pass(pay):
    answer = "Your rate is $47.39 an hour, so 6 hours comes to $284.34. Base is $27.08."
    assert check_numbers(answer, pay) == []


def test_a_figure_the_calculator_did_not_produce_is_wrong(pay):
    assert check_numbers("You should get $285.00 in total.", pay) == ["$285.00"]


def test_figures_printed_in_a_retrieved_clause_are_allowed():
    assert check_numbers("The evening loading is $2.95 per hour [cite:29.2].", None, HITS) == []


def test_any_figure_without_calculator_or_clause_is_wrong():
    assert check_numbers("You get about $30 an hour.", None, HITS) == ["$30"]


@pytest.mark.parametrize("text", ["$284.34", "$ 284.34", "$284.340"])
def test_figure_formats(pay, text):
    assert check_numbers(f"Total {text}.", pay) == []


def test_thousands_separator():
    hit = FakeHit("24.1", "The annual salary must be at least $1,119.10 a week.")
    assert check_numbers("At least $1,119.10 a week [cite:24.1].", None, [hit]) == []


def test_numbers_without_a_dollar_sign_are_not_checked(pay):
    assert check_numbers("You worked 6 hours at 175%.", pay) == []


def test_wrong_number_makes_the_whole_answer_fail(pay):
    judge = FakeJudge({"total": "150%"})
    r = verify("Your total is $300.00 [cite:28.2].", HITS, pay, judge=judge)
    assert r.supported and r.wrong_numbers == ["$300.00"] and not r.ok


# --- retry feedback and eval metrics ----------------------------------------------------


def test_feedback_lists_every_problem(pay):
    r = verify("Overtime is 300% [cite:41.1]. Total $1.00 [cite:28.2].", HITS, pay,
               judge=FakeJudge({}))
    text = r.feedback()
    assert "41.1 was not among the retrieved clauses" in text
    assert "$1.00 is not in the calculator output" in text


def test_summarise():
    judge = FakeJudge({"Overtime": "150%"})
    good = verify("Overtime is 150% [cite:28.2].", HITS, judge=judge)
    bad = verify("Overtime is 150% [cite:28.2]. Breaks are optional [cite:16.1]. "
                 "Ask your boss.", HITS, judge=judge)
    s = summarise([good, bad])
    assert s["claims"] == 4
    assert s["citation_precision"] == pytest.approx(2 / 3)  # the uncited claim isn't counted
    assert s["unsupported_claim_rate"] == pytest.approx(2 / 4)
    assert s["wrong_number_rate"] == 0


def test_summarise_with_nothing():
    assert summarise([])["citation_precision"] == 0.0