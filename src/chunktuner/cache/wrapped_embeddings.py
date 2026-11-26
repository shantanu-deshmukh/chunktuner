"""Wrap an ``EmbeddingFunction`` or ``ContextualizedEmbeddingFunction`` with SQLite caching."""

import hashlib
from pathlib import Path
from typing import TypeVar

from chunktuner.cache.embedding_cache import EmbeddingCache, default_embedding_db_path
from chunktuner.models import ContextualizedEmbeddingFunction, EmbeddingFunction

F = TypeVar("F", bound=EmbeddingFunction | ContextualizedEmbeddingFunction)


class CachedEmbeddingFunction:
    """Delegates to ``inner`` while reading/writing vectors through `EmbeddingCache`."""

    def __init__(self, inner: EmbeddingFunction, cache: EmbeddingCache):
        self._inner = inner
        self._cache = cache
        self.profile_name = inner.profile_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float] | None] = [self._cache.get(t) for t in texts]
        missing_idx = [i for i, v in enumerate(results) if v is None]
        if missing_idx:
            batch = [texts[i] for i in missing_idx]
            fresh = self._inner.embed_documents(batch)
            for i, vec in zip(missing_idx, fresh, strict=True):
                self._cache.set(texts[i], vec)
                results[i] = vec
        if any(v is None for v in results):
            missing = [i for i, v in enumerate(results) if v is None]
            raise RuntimeError(
                "Cache invariant violated: "
                f"{len(missing)} embedding slot(s) still None after fetch "
                f"(indices: {missing[:5]}). This is a bug in CachedEmbeddingFunction."
            )
        return results  # type: ignore[return-value]

    def embed_query(self, text: str) -> list[float]:
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        vec = self._inner.embed_query(text)
        self._cache.set(text, vec)
        return vec


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def contextual_span_key(doc_text: str, spans: list[tuple[int, int]], span: tuple[int, int]) -> str:
    """Cache key text for one chunk span of a contextualized group.

    A chunk's contextualized vector depends on the document and on every span of the group
    (late chunking pools by span; hosted APIs see all chunks), so the key covers all three.
    """
    return f"ctx\x00{_sha256(doc_text)}\x00{_sha256(repr(spans))}\x00{span[0]}:{span[1]}"


def contextual_query_key(text: str) -> str:
    """Cache key text for a query embedded by a contextualized backend."""
    return f"ctx-q\x00{text}"


class CachedContextualizedEmbeddingFunction:
    """Delegates to a contextualized ``inner`` while caching vectors in `EmbeddingCache`.

    Keys use `contextual_span_key` / `contextual_query_key` in the existing table (model
    column = ``inner.profile_name``), so ``cache clear --model`` covers these rows. Only
    groups with at least one missing span are sent to ``inner``.
    """

    def __init__(self, inner: ContextualizedEmbeddingFunction, cache: EmbeddingCache):
        self._inner = inner
        self._cache = cache
        self.profile_name = inner.profile_name

    def embed_chunk_groups(
        self, groups: list[tuple[str, list[tuple[int, int]]]]
    ) -> list[list[list[float]]]:
        results: list[list[list[float]] | None] = []
        missing: list[int] = []
        for gi, (text, spans) in enumerate(groups):
            hits = [self._cache.get(contextual_span_key(text, spans, sp)) for sp in spans]
            if any(h is None for h in hits):
                results.append(None)
                missing.append(gi)
            else:
                results.append(hits)  # type: ignore[arg-type]
        if missing:
            fresh = self._inner.embed_chunk_groups([groups[gi] for gi in missing])
            if len(fresh) != len(missing):
                raise ValueError(
                    f"Embedding backend {self.profile_name!r} returned {len(fresh)} groups "
                    f"for {len(missing)} requested"
                )
            for gi, vecs in zip(missing, fresh, strict=True):
                text, spans = groups[gi]
                if len(vecs) != len(spans):
                    raise ValueError(
                        f"Embedding backend {self.profile_name!r} returned {len(vecs)} vectors "
                        f"for {len(spans)} spans"
                    )
                for sp, vec in zip(spans, vecs, strict=True):
                    self._cache.set(contextual_span_key(text, spans, sp), vec)
                results[gi] = vecs
        return results  # type: ignore[return-value]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float] | None] = [
            self._cache.get(contextual_query_key(t)) for t in texts
        ]
        missing = [i for i, v in enumerate(results) if v is None]
        if missing:
            fresh = self._inner.embed_queries([texts[i] for i in missing])
            for i, vec in zip(missing, fresh, strict=True):
                self._cache.set(contextual_query_key(texts[i]), vec)
                results[i] = vec
        return results  # type: ignore[return-value]


def maybe_cache_embeddings(
    fn: F,
    cache_dir: Path,
    *,
    enabled: bool = True,
) -> F:
    """Wrap a real embedding function (independent or contextualized) with the SQLite cache.

    Returns ``fn`` unchanged when ``enabled`` is False, ``fn`` is a Dummy (deterministic and
    free — caching would only add I/O), or ``fn`` is already cached. The cache is keyed by
    ``fn.profile_name`` (the embedding model id), so results are identical with and without
    the cache.
    """
    from chunktuner.eval.contextual_embeddings import DummyContextualizedEmbeddingFunction
    from chunktuner.eval.embeddings import DummyEmbeddingFunction

    skip = (
        DummyEmbeddingFunction,
        DummyContextualizedEmbeddingFunction,
        CachedEmbeddingFunction,
        CachedContextualizedEmbeddingFunction,
    )
    if not enabled or isinstance(fn, skip):
        return fn
    cache = EmbeddingCache(default_embedding_db_path(cache_dir), fn.profile_name)
    if isinstance(fn, ContextualizedEmbeddingFunction):
        return CachedContextualizedEmbeddingFunction(fn, cache)  # type: ignore[return-value]
    return CachedEmbeddingFunction(fn, cache)  # type: ignore[arg-type,return-value]
