"""D12: evaluator embedding mode (independent | contextualized)."""

import pytest

from chunktuner.eval.contextual_embeddings import DummyContextualizedEmbeddingFunction
from chunktuner.eval.embeddings import DummyEmbeddingFunction
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.rerankers import DummyReranker
from tests._extras import require_extra
from tests.unit.test_retrieval_pipeline import CFG, DISTRACTOR, TARGET, ParagraphStrategy, _ds

STRATEGY = ParagraphStrategy()


def _strip_latency(res: object) -> dict:
    d = res.model_dump()  # type: ignore[attr-defined]
    d["metrics"].pop("embedding_latency_ms")
    return d


class SpyContextual(DummyContextualizedEmbeddingFunction):
    def __init__(self) -> None:
        super().__init__(profile_name="spy/ctx")
        self.group_calls: list[list[tuple[str, list[tuple[int, int]]]]] = []
        self.query_calls: list[list[str]] = []

    def embed_chunk_groups(self, groups):  # type: ignore[no-untyped-def]
        self.group_calls.append(list(groups))
        return super().embed_chunk_groups(groups)

    def embed_queries(self, texts):  # type: ignore[no-untyped-def]
        self.query_calls.append(list(texts))
        return super().embed_queries(texts)


class TargetOnly:
    """Contextualized double: only TARGET paragraph 1 matches the query direction."""

    profile_name = "target-only"

    def embed_chunk_groups(self, groups):  # type: ignore[no-untyped-def]
        out = []
        for text, spans in groups:
            out.append(
                [[1.0, 0.0] if text[a:b].startswith("zebra") else [0.0, 1.0] for a, b in spans]
            )
        return out

    def embed_queries(self, texts):  # type: ignore[no-untyped-def]
        return [[1.0, 0.0] for _ in texts]


def test_default_is_independent_and_unchanged() -> None:
    ds = _ds(TARGET, 1, n=3)
    docs = [TARGET, DISTRACTOR]
    base = Evaluator(DummyEmbeddingFunction()).evaluate(STRATEGY, CFG, docs, ds)
    explicit = Evaluator(DummyEmbeddingFunction(), embedding_mode="independent").evaluate(
        STRATEGY, CFG, docs, ds
    )
    assert _strip_latency(base) == _strip_latency(explicit)
    assert base.metrics.embedding_mode == "independent"


def test_contextualized_dummy_runs_and_records_mode() -> None:
    spy = SpyContextual()
    ev = Evaluator(spy, embedding_mode="contextualized", batch_size=2)
    ds = _ds(TARGET, 1, n=3)
    res = ev.evaluate(STRATEGY, CFG, [TARGET, DISTRACTOR], ds)
    assert res.metrics.embedding_mode == "contextualized"
    assert res.embedding_profile == "spy/ctx"
    # One group call per evaluate, documents in first-appearance order with all their spans.
    assert len(spy.group_calls) == 1
    groups = spy.group_calls[0]
    assert [g[0] for g in groups] == [TARGET.content, DISTRACTOR.content]
    for text, spans in groups:
        assert len(spans) == len(text.split("\n\n"))
    # Queries batched by batch_size.
    assert spy.query_calls == [["zebra", "zebra"], ["zebra"]]
    indep = Evaluator(DummyEmbeddingFunction()).evaluate(STRATEGY, CFG, [TARGET, DISTRACTOR], ds)
    assert res.metrics.total_embedding_tokens == indep.metrics.total_embedding_tokens


def test_contextualized_vectors_scatter_to_the_right_chunks() -> None:
    ev = Evaluator(TargetOnly(), embedding_mode="contextualized")  # type: ignore[arg-type]
    res = ev.evaluate(STRATEGY, CFG, [DISTRACTOR, TARGET], _ds(TARGET, 1))
    assert res.metrics.mrr == 1.0
    assert res.metrics.corpus_mrr == 1.0


def test_hybrid_with_reranker_and_contextualized() -> None:
    require_extra("bm25", "bm25s")
    ev = Evaluator(
        SpyContextual(),
        retrieval_mode="hybrid",
        reranker=DummyReranker(),
        embedding_mode="contextualized",
    )
    res = ev.evaluate(STRATEGY, CFG, [TARGET, DISTRACTOR], _ds(TARGET, 1))
    assert res.metrics.embedding_mode == "contextualized"
    assert res.metrics.retrieval_mode == "hybrid"
    assert res.metrics.reranker == "dummy/rerank"
    assert res.metrics.mrr == 1.0


def test_bm25_records_no_embedding_mode() -> None:
    require_extra("bm25", "bm25s")
    res = Evaluator(DummyEmbeddingFunction(), retrieval_mode="bm25").evaluate(
        STRATEGY, CFG, [TARGET, DISTRACTOR], _ds(TARGET, 1)
    )
    assert res.metrics.embedding_mode is None


def test_contextualized_with_bm25_is_rejected() -> None:
    with pytest.raises(ValueError, match="contextualized.*bm25"):
        Evaluator(
            DummyContextualizedEmbeddingFunction(),
            retrieval_mode="bm25",
            embedding_mode="contextualized",
        )


def test_contextualized_needs_contextualized_function() -> None:
    with pytest.raises(ValueError, match="embed_chunk_groups"):
        Evaluator(DummyEmbeddingFunction(), embedding_mode="contextualized")


def test_invalid_embedding_mode() -> None:
    with pytest.raises(ValueError, match="embedding_mode must be one of"):
        Evaluator(DummyEmbeddingFunction(), embedding_mode="late")  # type: ignore[arg-type]
