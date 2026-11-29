"""RagasBridge against fake RAGAS 0.4 LLM / embeddings (no network)."""

import asyncio
import logging
import math
import re
from typing import Any

import pytest

from tests._extras import require_extra

require_extra("ragas", "ragas.metrics.collections")

from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput  # noqa: E402
from ragas.metrics.collections.faithfulness.util import (  # noqa: E402
    NLIStatementOutput,
    StatementGeneratorOutput,
)

from chunktuner.cache.embedding_cache import EmbeddingCache  # noqa: E402
from chunktuner.cache.wrapped_embeddings import CachedEmbeddingFunction  # noqa: E402
from chunktuner.eval import ragas_bridge as rb  # noqa: E402
from chunktuner.eval.contextual_embeddings import (  # noqa: E402
    DummyContextualizedEmbeddingFunction,
)
from chunktuner.eval.embeddings import DummyEmbeddingFunction  # noqa: E402
from chunktuner.eval.ragas_bridge import RagasBridge  # noqa: E402

# Markers drive the fake judge: each ZQGOOD*/ZQBAD* token in an answer is one statement,
# supported (verdict 1) for GOOD, unsupported (0) for BAD. Answers containing ZQBAD are
# noncommittal for answer relevancy. ZQBOOM raises; answers without markers yield no
# statements (faithfulness NaN). Questions and contexts never contain markers.
_MARK = re.compile(r"ZQ(?:GOOD|BAD|BOOM)\w*")


class FakeLLM(InstructorBaseRagasLLM):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, prompt: str, response_model: Any) -> Any:
        return asyncio.run(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt: str, response_model: Any) -> Any:
        self.calls.append(response_model.__name__)
        marks = list(dict.fromkeys(_MARK.findall(prompt)))
        if any(m.startswith("ZQBOOM") for m in marks):
            raise RuntimeError("judge exploded")
        if response_model is StatementGeneratorOutput:
            return StatementGeneratorOutput(statements=marks)
        if response_model is NLIStatementOutput:
            return NLIStatementOutput.model_validate(
                {
                    "statements": [
                        {"statement": m, "reason": "r", "verdict": int("GOOD" in m)} for m in marks
                    ]
                }
            )
        if response_model is AnswerRelevanceOutput:
            noncommittal = int(any("BAD" in m for m in marks))
            return AnswerRelevanceOutput(question="generated", noncommittal=noncommittal)
        raise AssertionError(f"unexpected response model {response_model}")


class FakeEmbeddings(BaseRagasEmbedding):
    """Every text maps to the same vector, so cosine similarity is 1."""

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return [1.0, 0.0, 0.0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_text(text)


class FakeQueryEmbedder:
    """Non-dummy independent embedding function (embed_query only)."""

    profile_name = "fake/query"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.seen.append(text)
        return [1.0, 0.0]


class FakeContextualEmbedder:
    """Non-dummy contextualized embedding function (embed_queries only)."""

    profile_name = "fake/ctx"

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed_chunk_groups(self, groups: list) -> list:
        return [[[1.0, 0.0] for _ in spans] for _, spans in groups]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[0.0, 1.0] for _ in texts]


QS = ["What is one?", "What is two?", "What is three?"]
CTXS = [["Context one."], ["Context two."], ["Context three."]]
ANS = ["ZQGOOD", "ZQBAD", "ZQGOODa ZQBADb"]


def _bridge(**kw: Any) -> RagasBridge:
    kw.setdefault("llm", FakeLLM())
    return RagasBridge("fake/model", **kw)


def test_faithfulness_and_relevancy_means() -> None:
    out = _bridge(embeddings=FakeEmbeddings()).compute(QS, CTXS, ANS, ["a", "b", "c"])
    # Faithfulness: 1.0, 0.0, 0.5 -> 0.5. Relevancy: 1.0, 0 (noncommittal), 0 -> 1/3.
    assert out["faithfulness"] == pytest.approx(0.5)
    assert out["answer_relevancy"] == pytest.approx(1 / 3)


def test_nan_skipped_in_mean_and_all_nan_is_none() -> None:
    out = _bridge(embeddings=FakeEmbeddings()).compute(
        QS[:2], CTXS[:2], ["ZQGOOD", "no markers here"]
    )
    assert out["faithfulness"] == pytest.approx(1.0)

    out = _bridge(embedding_fn=DummyEmbeddingFunction()).compute(
        QS[:2], CTXS[:2], ["plain", "also plain"]
    )
    assert out == {"faithfulness": None, "answer_relevancy": None}


def test_mean_helper() -> None:
    assert rb._mean([1.0, math.nan, 0.0]) == pytest.approx(0.5)
    assert rb._mean([math.nan]) is None
    assert rb._mean([]) is None


def test_per_query_exception_logged_and_excluded(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="chunktuner.eval.ragas_bridge"):
        out = _bridge(embeddings=FakeEmbeddings()).compute(
            QS[:2], CTXS[:2], ["ZQGOOD", "ZQBOOM"], ["q-ok", "q-boom"]
        )
    assert out["faithfulness"] == pytest.approx(1.0)
    assert out["answer_relevancy"] == pytest.approx(1.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("'q-boom'" in m and "judge exploded" in m for m in msgs)
    assert not any("'q-ok'" in m for m in msgs)


def test_dummy_embedding_skips_relevancy(caplog: pytest.LogCaptureFixture) -> None:
    llm = FakeLLM()
    with caplog.at_level(logging.WARNING, logger="chunktuner.eval.ragas_bridge"):
        out = _bridge(llm=llm, embedding_fn=DummyEmbeddingFunction()).compute(QS, CTXS, ANS)
    assert out["faithfulness"] == pytest.approx(0.5)
    assert out["answer_relevancy"] is None
    assert "AnswerRelevanceOutput" not in llm.calls
    assert any("answer_relevancy skipped" in r.getMessage() for r in caplog.records)


def test_cached_dummy_embedding_skips_relevancy(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cached = CachedEmbeddingFunction(
        DummyEmbeddingFunction(), EmbeddingCache(tmp_path / "e.db", "dummy")
    )
    assert rb.is_dummy_embedding(cached)
    out = _bridge(embedding_fn=cached).compute(QS, CTXS, ANS)
    assert out["faithfulness"] == pytest.approx(0.5)
    assert out["answer_relevancy"] is None


def test_is_dummy_embedding() -> None:
    assert rb.is_dummy_embedding(None)
    assert rb.is_dummy_embedding(DummyEmbeddingFunction())
    assert rb.is_dummy_embedding(DummyContextualizedEmbeddingFunction())
    assert not rb.is_dummy_embedding(FakeQueryEmbedder())
    assert not rb.is_dummy_embedding(FakeContextualEmbedder())


def test_independent_embedding_fn_adapted() -> None:
    fn = FakeQueryEmbedder()
    out = _bridge(embedding_fn=fn).compute(QS[:1], CTXS[:1], ["ZQGOOD"])
    assert out["answer_relevancy"] == pytest.approx(1.0)
    assert QS[0] in fn.seen
    assert "generated" in fn.seen


def test_contextualized_embedding_fn_adapted() -> None:
    fn = FakeContextualEmbedder()
    out = _bridge(embedding_fn=fn).compute(QS[:1], CTXS[:1], ["ZQGOOD"])
    assert out["answer_relevancy"] == pytest.approx(1.0)
    flat = [t for batch in fn.batches for t in batch]
    assert QS[0] in flat and "generated" in flat


def test_adapter_is_ragas_embedding() -> None:
    adapter = rb._make_embedding_adapter(FakeQueryEmbedder())
    assert isinstance(adapter, BaseRagasEmbedding)
    assert adapter.embed_texts(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert asyncio.run(adapter.aembed_text("a")) == [1.0, 0.0]


def test_compute_inside_running_event_loop() -> None:
    async def main() -> dict[str, float | None]:
        asyncio.get_running_loop()
        return _bridge(embeddings=FakeEmbeddings()).compute(QS, CTXS, ANS)

    out = asyncio.run(main())
    assert out["faithfulness"] == pytest.approx(0.5)
    assert out["answer_relevancy"] == pytest.approx(1 / 3)


def test_telemetry_default_true(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    rb.disable_ragas_telemetry()
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"


def test_telemetry_user_value_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "false")
    rb.disable_ragas_telemetry()
    assert rb.ragas_installed()
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "false"


def test_build_llm_api_shape() -> None:
    """Guard for RAGAS internals: LiteLLMStructuredLLM ctor / attributes (no network)."""
    from ragas.llms.litellm_llm import LiteLLMStructuredLLM

    llm = RagasBridge(
        "openrouter/some-model", api_base="http://localhost:9999", api_key="sk-test"
    ).build_llm()
    assert isinstance(llm, LiteLLMStructuredLLM)
    assert isinstance(llm, InstructorBaseRagasLLM)
    assert llm.model == "openrouter/some-model"
    assert llm.provider == "litellm"
    assert llm.model_args["temperature"] == 0.0
    assert llm.model_args["api_base"] == "http://localhost:9999"
    assert llm.model_args["api_key"] == "sk-test"


def test_build_llm_omits_unset_provider_kwargs() -> None:
    llm = RagasBridge("some/model").build_llm()
    assert "api_base" not in llm.model_args
    assert "api_key" not in llm.model_args


def test_ragas_missing_returns_nones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rb, "ragas_installed", lambda: False)
    llm = FakeLLM()
    out = _bridge(llm=llm, embeddings=FakeEmbeddings()).compute(QS, CTXS, ANS)
    assert out == {"faithfulness": None, "answer_relevancy": None}
    assert llm.calls == []
