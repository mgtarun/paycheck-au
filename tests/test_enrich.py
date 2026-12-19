"""Chunk enrichment: keyword cleaning, resume, stale keys and what gets embedded. No network."""
import json
import types

import pytest

from app import config
from ingest import enrich as E
from ingest.embed import search_text

CHUNKS = [
    {"clause": "29.2", "text": "Monday to Friday 7.00 pm to midnight"},
    {"clause": "28.1", "text": "Overtime is work beyond ordinary hours"},
]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return types.SimpleNamespace(keywords=["Evening Rate", "evening rate", " night shift. ", "x" * 80])


@pytest.fixture
def award_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    (tmp_path / "TEST_chunks.json").write_text(json.dumps(CHUNKS), encoding="utf-8")
    return tmp_path


def test_clean():
    assert E.clean(["Evening Rate", "evening rate", " night shift. ", "", "x" * 80]) == \
        ["evening rate", "night shift"]
    assert len(E.clean([f"w{i}" for i in range(30)])) == E.MAX_KEYWORDS


def test_key_depends_only_on_text():
    assert E.chunk_key("abc") == E.chunk_key("abc")
    assert E.chunk_key("abc") != E.chunk_key("abd")


def test_enrich_writes_file_and_resumes(award_dir):
    llm = FakeLLM()
    assert E.enrich("TEST", llm=llm) == 2
    data = E.load_keywords("TEST")
    assert data[E.chunk_key(CHUNKS[0]["text"])] == {"clause": "29.2", "keywords": ["evening rate", "night shift"]}
    assert E.enrich("TEST", llm=llm) == 0          # second run: nothing to do
    assert llm.calls == 2


def test_limit_and_force(award_dir):
    llm = FakeLLM()
    assert E.enrich("TEST", llm=llm, limit=1) == 1
    assert E.enrich("TEST", llm=llm, force=True) == 2


def test_stale_keys_removed(award_dir):
    E.save_keywords("TEST", {"oldkey": {"clause": "1", "keywords": ["gone"]}})
    E.enrich("TEST", llm=FakeLLM())
    assert "oldkey" not in E.load_keywords("TEST")


def test_search_text_adds_keywords_only_when_present():
    kw = {E.chunk_key(CHUNKS[0]["text"]): {"clause": "29.2", "keywords": ["evening rate", "night shift"]}}
    assert search_text(CHUNKS[0], kw).startswith("Search keywords: evening rate, night shift\n")
    assert search_text(CHUNKS[0], kw).endswith(CHUNKS[0]["text"])
    assert search_text(CHUNKS[1], kw) == CHUNKS[1]["text"]


class CrashingLLM(FakeLLM):
    def invoke(self, messages):
        if self.calls == 1:
            raise KeyboardInterrupt
        return super().invoke(messages)


def test_progress_saved_on_crash(award_dir):
    with pytest.raises(KeyboardInterrupt):
        E.enrich("TEST", llm=CrashingLLM())
    assert len(E.load_keywords("TEST")) == 1      # the finished chunk was kept