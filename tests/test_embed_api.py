"""Embedding backend switch (api/local), query cache and the Schedule filter. No network."""
import types

import pytest

import app.retriever as R
from app import config
from ingest.embed import is_schedule


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.embeddings = self

    def create(self, model, input):
        self.calls += 1
        data = [types.SimpleNamespace(index=i, embedding=[3.0, 4.0 + i]) for i in range(len(input))]
        return types.SimpleNamespace(data=list(reversed(data)))   # the API may reorder


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(config, "EMBED_BACKEND", "api")
    monkeypatch.setattr(R, "get_embed_client", lambda: client)
    R.encode_query.cache_clear()
    yield client
    R.encode_query.cache_clear()


def test_batches_keeps_order_and_normalizes(fake):
    out = R.encode_dense(["a", "b", "c"], batch=2)
    assert fake.calls == 2
    assert out[0] == [0.6, 0.8]          # index 0 comes first, unit length


def test_same_question_embedded_once(fake):
    R.encode_query("overtime")
    R.encode_query("overtime")
    assert fake.calls == 1


def test_unknown_backend(monkeypatch):
    monkeypatch.setattr(config, "EMBED_BACKEND", "gpu")
    with pytest.raises(ValueError):
        R.encode_dense(["x"])


def test_missing_key(monkeypatch):
    monkeypatch.setattr(config, "EMBED_API_KEY", None)
    R.get_embed_client.cache_clear()
    with pytest.raises(RuntimeError):
        R.get_embed_client()


@pytest.mark.parametrize("clause, expected", [
    ("28.1", False), ("29.2(a)", False), ("B.3", True), ("Schedule J", True), ("", True),
])
def test_is_schedule(clause, expected):
    assert is_schedule(clause) is expected


def test_filter_drops_schedules():
    flt = R.award_filter("MA000009", schedules=False)
    assert flt.must[0].key == "award"
    assert flt.must_not[0].key == "is_schedule"


def test_filter_keeps_schedules():
    flt = R.award_filter("MA000009", schedules=True)
    assert not flt.must_not


def test_no_filter_when_nothing_to_filter():
    assert R.award_filter(None, schedules=True) is None