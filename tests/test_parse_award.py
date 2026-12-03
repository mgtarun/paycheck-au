"""Tests for ingest/parse_award.py.

Each test parses a tiny made-up award page that uses the same CSS classes as the
real FWC HTML, so they run in milliseconds and need no saved award file.
"""
import pytest
from bs4 import BeautifulSoup

from ingest import parse_award as pa

PAGE = """
<html><body>
<nav><p class="Level1">99. Site menu link</p></nav>
<div id="award">
  <p class="TOC1">28. Overtime ........ 30</p>
  <p class="Partheading">Part 5— Overtime and Penalty Rates</p>
  <p class="Level1">28. Overtime</p>
  <p class="Level2Bold">28.1 Reasonable overtime</p>
  <p>(a) An employer may require an employee to work reasonable overtime.</p>
  <p class="History">[28.1 varied by PR12345]</p>
  <p class="Level2">28.2 Overtime is paid for time worked in excess of ordinary hours.</p>
  <p class="Level1">29. Penalty rates</p>
  <p class="Level2Bold">29.2 Penalty rates</p>
  <table class="MsoNormalTable">
    <tr><td><p class="AMODTable">Day</p></td><td><p class="AMODTable">Casual</p></td></tr>
    <tr><td><p class="AMODTable">Sunday</p></td><td><p class="AMODTable">175%</p></td></tr>
  </table>
  <p class="Subdocument">Schedule B — Summary of Hourly Rates of Pay</p>
  <p class="SubLevel1Bold">B.1 Adult employees</p>
  <p>Level 2 | $27.08</p>
</div>
</body></html>
"""


@pytest.fixture
def chunks(monkeypatch):
    monkeypatch.setattr(pa, "AWARD", "MA000009")
    soup = BeautifulSoup(PAGE, "lxml")
    return pa.to_chunks(pa.build_sections(soup))


def by_clause(chunks, clause):
    found = [c for c in chunks if c["clause"] == clause]
    assert found, f"no chunk for clause {clause}"
    return found[0]


def test_one_chunk_per_subclause(chunks):
    assert [c["clause"] for c in chunks] == ["28.1", "28.2", "29.2", "B.1"]


def test_chunk_fields_and_header(chunks):
    c = by_clause(chunks, "28.1")
    assert c["award"] == "MA000009"
    assert c["parent_clause"] == "28"
    assert c["title"] == "Overtime"
    assert c["part"] == "Part 5— Overtime and Penalty Rates"
    assert c["text"].startswith(
        "[MA000009 > Part 5— Overtime and Penalty Rates > 28. Overtime > 28.1 Reasonable overtime]"
    )
    assert "reasonable overtime." in c["text"]          # body text kept


def test_history_toc_and_site_menu_are_skipped(chunks):
    everything = " ".join(c["text"] for c in chunks)
    assert "PR12345" not in everything                   # History note
    assert "........" not in everything                  # table of contents
    assert "Site menu" not in everything                 # outside the award body


def test_plain_subclause_line_keeps_its_text(chunks):
    c = by_clause(chunks, "28.2")
    assert "in excess of ordinary hours" in c["text"]


def test_table_becomes_pipe_rows(chunks):
    c = by_clause(chunks, "29.2")
    assert "Day | Casual" in c["text"]
    assert "Sunday | 175%" in c["text"]


def test_schedule_chunks(chunks):
    c = by_clause(chunks, "B.1")
    assert c["parent_clause"] == "Schedule B"
    assert c["title"] == "Summary of Hourly Rates of Pay"
    assert c["part"] == ""                               # schedules sit outside the Parts
    assert "[MA000009 > Schedule B Summary of Hourly Rates of Pay > B.1 Adult employees]" in c["text"]


def test_long_subclause_is_split_with_one_paragraph_overlap(monkeypatch):
    monkeypatch.setattr(pa, "AWARD", "MA000009")
    monkeypatch.setattr(pa, "MAX_CHARS", 100)
    paras = "".join(f"<p>Paragraph {i} " + "x" * 40 + "</p>" for i in range(5))
    page = (f'<div><p class="Level1">10. Part-time employees</p>'
            f'<p class="Level2Bold">10.1 Rules</p>{paras}</div>')
    out = pa.to_chunks(pa.build_sections(BeautifulSoup(page, "lxml")))

    assert len(out) > 1                                  # it was split
    assert all(c["clause"] == "10.1" for c in out)       # every piece keeps the clause
    everything = " ".join(c["text"] for c in out)
    assert all(f"Paragraph {i} " in everything for i in range(5))   # nothing lost
    first_last = out[0]["text"].splitlines()[-1]
    assert out[1]["text"].splitlines()[1] == first_last  # last paragraph repeated
    assert all(c["text"].startswith("[MA000009 > 10. Part-time employees > 10.1 Rules]")
               for c in out)                             # every piece keeps the header


def test_award_code_is_not_read_at_import():
    # Importing under pytest must not pick up pytest's own command line arguments.
    assert pa.AWARD == "MA000009"