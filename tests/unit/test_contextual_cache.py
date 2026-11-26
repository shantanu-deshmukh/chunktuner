"""D12: SQLite caching of contextualized embeddings."""

from pathlib import Path
from typing import Any

from chunktuner.cache.embedding_cache import EmbeddingCache
from chunktuner.cache.wrapped_embeddings import (
    CachedContextualizedEmbeddingFunction,
    CachedEmbeddingFunction,
    contextual_query_key,
    contextual_span_key,
    maybe_cache_embeddings,
)
from chunktuner.eval.contextual_embeddings import DummyContextualizedEmbeddingFunction
from chunktuner.models import ContextualizedEmbeddingFunction


class CountingContextual:
    """Non-dummy contextualized double (so `maybe_cache_embeddings` wraps it)."""

    profile_name = "counting/ctx"

    def __init__(self) -> None:
        self._inner = DummyContextualizedEmbeddingFunction()
        self.group_calls: list[list[Any]] = []
        self.query_calls: list[list[str]] = []

    def embed_chunk_groups(self, groups):  # type: ignore[no-untyped-def]
        self.group_calls.append(list(groups))
        return self._inner.embed_chunk_groups(groups)

    def embed_queries(self, texts):  # type: ignore[no-untyped-def]
        self.query_calls.append(list(texts))
        return self._inner.embed_queries(texts)


DOC_A = "alpha beta gamma delta"
DOC_B = "epsilon zeta eta"
GROUPS = [(DOC_A, [(0, 10), (11, 22)]), (DOC_B, [(0, 7), (8, 16)])]


def _wrapped(tmp_path: Path) -> tuple[CachedContextualizedEmbeddingFunction, CountingContextual]:
    inner = CountingContextual()
    cache = EmbeddingCache(tmp_path / "e.sqlite", inner.profile_name)
    return CachedContextualizedEmbeddingFunction(inner, cache), inner


def test_cold_equals_warm(tmp_path: Path) -> None:
    wrapped, inner = _wrapped(tmp_path)
    assert isinstance(wrapped, ContextualizedEmbeddingFunction)
    assert wrapped.profile_name == "counting/ctx"
    cold = wrapped.embed_chunk_groups(GROUPS)
    assert cold == CountingContextual().embed_chunk_groups(GROUPS)
    assert len(inner.group_calls) == 1
    warm = wrapped.embed_chunk_groups(GROUPS)
    assert warm == cold
    assert len(inner.group_calls) == 1
    # A fresh process (new wrapper, same db) also hits.
    again, inner2 = _wrapped(tmp_path)
    assert again.embed_chunk_groups(GROUPS) == cold
    assert inner2.group_calls == []


def test_changing_one_span_misses_only_that_group(tmp_path: Path) -> None:
    wrapped, inner = _wrapped(tmp_path)
    wrapped.embed_chunk_groups(GROUPS)
    changed = [GROUPS[0], (DOC_B, [(0, 7), (8, 12)])]
    out = wrapped.embed_chunk_groups(changed)
    assert inner.group_calls[-1] == [changed[1]]
    assert out == CountingContextual().embed_chunk_groups(changed)
    assert len(inner.group_calls) == 2


def test_empty_groups_and_queries_cached(tmp_path: Path) -> None:
    wrapped, inner = _wrapped(tmp_path)
    assert wrapped.embed_chunk_groups([("x", [])]) == [[]]
    assert inner.group_calls == []
    q1 = wrapped.embed_queries(["q1", "q2"])
    assert q1 == CountingContextual().embed_queries(["q1", "q2"])
    q2 = wrapped.embed_queries(["q2", "q3"])
    assert q2[0] == q1[1]
    assert inner.query_calls == [["q1", "q2"], ["q3"]]


def test_key_helpers() -> None:
    k = contextual_span_key(DOC_A, [(0, 10), (11, 22)], (0, 10))
    assert k.startswith("ctx\x00") and k.endswith("\x000:10")
    assert k != contextual_span_key(DOC_A, [(0, 10), (11, 20)], (0, 10))
    assert contextual_query_key("hi") == "ctx-q\x00hi"


def test_maybe_cache_wraps_both_kinds(tmp_path: Path) -> None:
    dummy = DummyContextualizedEmbeddingFunction()
    assert maybe_cache_embeddings(dummy, tmp_path) is dummy
    real_ctx = CountingContextual()
    wrapped = maybe_cache_embeddings(real_ctx, tmp_path)
    assert isinstance(wrapped, CachedContextualizedEmbeddingFunction)
    assert maybe_cache_embeddings(wrapped, tmp_path) is wrapped
    assert maybe_cache_embeddings(real_ctx, tmp_path, enabled=False) is real_ctx

    class RealIndependent:
        profile_name = "real/indep"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0]

    indep = maybe_cache_embeddings(RealIndependent(), tmp_path)
    assert isinstance(indep, CachedEmbeddingFunction)
    assert maybe_cache_embeddings(indep, tmp_path) is indep
