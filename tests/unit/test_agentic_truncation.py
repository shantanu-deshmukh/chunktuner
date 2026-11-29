"""AgenticStrategy truncation metadata and offset clamp logging."""

import logging
from types import SimpleNamespace

import pytest

from chunktuner.chunking.agentic import AgenticStrategy
from chunktuner.config import DEFAULT_LLM_MODEL
from chunktuner.models import ChunkConfig, Document


def test_agentic_stamps_metadata_when_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("chunktuner.chunking.agentic.MAX_CHARS", 10)

    class _Msg:
        content = '{"chunks": [{"start_offset": 0, "end_offset": 10}]}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    import litellm

    monkeypatch.setattr(litellm, "completion", lambda *a, **k: _Resp())

    doc = Document(id="d1", content="0123456789abcdefghij", content_type="text")
    strat = AgenticStrategy()
    chunks = strat.chunk(doc, ChunkConfig(name="agentic", params={"max_propositions": 5}))

    assert len(chunks) >= 1
    assert all(c.metadata.get("agentic_truncated") is True for c in chunks)
    assert all(c.metadata.get("agentic_truncated_at") == 10 for c in chunks)


def test_agentic_no_truncation_metadata_when_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When doc fits under MAX_CHARS, do not set truncation flags."""

    class _Msg:
        content = '{"chunks": [{"start_offset": 0, "end_offset": 5}]}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    import litellm

    monkeypatch.setattr(litellm, "completion", lambda *a, **k: _Resp())

    doc = Document(id="d2", content="short", content_type="text")
    strat = AgenticStrategy()
    chunks = strat.chunk(doc, ChunkConfig(name="agentic", params={"max_propositions": 5}))

    assert len(chunks) >= 1
    assert all(c.metadata.get("agentic_truncated") is None for c in chunks)


def test_agentic_logs_when_offsets_clamped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)

    class _Msg:
        content = '{"chunks": [{"start_offset": 0, "end_offset": 999}]}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    import litellm

    monkeypatch.setattr(litellm, "completion", lambda *a, **k: _Resp())

    doc = Document(id="d3", content="hello world", content_type="text")
    strat = AgenticStrategy()
    chunks = strat.chunk(doc, ChunkConfig(name="agentic", params={"max_propositions": 5}))

    assert len(chunks) >= 1
    assert "clamped LLM offsets" in caplog.text
    assert "d3" in caplog.text


def _record_completion(monkeypatch: pytest.MonkeyPatch, calls: list[dict]) -> None:
    import litellm

    def fake_completion(**kw: object) -> SimpleNamespace:
        calls.append(kw)
        content = '{"chunks": [{"start_offset": 0, "end_offset": 10}]}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(litellm, "completion", fake_completion)


@pytest.mark.parametrize(
    ("params", "ctor_model", "expected"),
    [
        ({"model": "cfg/model"}, "ctor/model", "cfg/model"),
        ({}, "ctor/model", "ctor/model"),
        ({}, None, DEFAULT_LLM_MODEL),
    ],
)
def test_agentic_model_precedence(
    monkeypatch: pytest.MonkeyPatch, params: dict, ctor_model: str | None, expected: str
) -> None:
    calls: list[dict] = []
    _record_completion(monkeypatch, calls)
    doc = Document(id="d1", content="0123456789abcdefghij", content_type="text")
    AgenticStrategy(model=ctor_model).chunk(doc, ChunkConfig(name="agentic", params=params))
    assert [c["model"] for c in calls] == [expected]


def test_agentic_default_grid_follows_constructor_model() -> None:
    assert AgenticStrategy().default_param_grid() == [
        {"model": DEFAULT_LLM_MODEL, "max_propositions": 30}
    ]
    assert AgenticStrategy(model="ctor/model").default_param_grid()[0]["model"] == "ctor/model"
