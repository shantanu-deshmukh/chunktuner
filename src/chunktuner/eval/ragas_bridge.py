"""RAGAS 0.4 faithfulness + answer relevancy (optional ``chunktuner[ragas]`` extra).

The judge LLM is the user's LiteLLM model string (plus ``api_base`` / ``api_key``), wrapped
in RAGAS's ``LiteLLMStructuredLLM`` — nothing defaults to OpenAI. Answer relevancy embeds
questions with the run's own embedding function; with a dummy embedding function it is
skipped (``None``). RAGAS usage telemetry is disabled unless ``RAGAS_DO_NOT_TRACK`` is set.
"""

import asyncio
import concurrent.futures
import logging
import math
import os
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)

_RAGAS_TELEMETRY_ENV = "RAGAS_DO_NOT_TRACK"
_MAX_CONCURRENCY = 8

_UNAVAILABLE: dict[str, float | None] = {
    "faithfulness": None,
    "answer_relevancy": None,
}


def disable_ragas_telemetry() -> None:
    """Turn RAGAS usage telemetry off unless the user already set ``RAGAS_DO_NOT_TRACK``."""
    os.environ.setdefault(_RAGAS_TELEMETRY_ENV, "true")


def ragas_installed() -> bool:
    """True if the RAGAS 0.4 metrics collections can be imported."""
    disable_ragas_telemetry()
    try:
        import ragas.metrics.collections  # noqa: F401
    except ImportError:
        return False
    return True


def _unwrap(fn: object) -> object:
    while hasattr(fn, "_inner"):
        fn = fn._inner
    return fn


def is_dummy_embedding(fn: object | None) -> bool:
    """True for ``None`` or a (possibly cached) dummy embedding function."""
    if fn is None:
        return True
    from chunktuner.eval.contextual_embeddings import DummyContextualizedEmbeddingFunction
    from chunktuner.eval.embeddings import DummyEmbeddingFunction

    return isinstance(_unwrap(fn), DummyEmbeddingFunction | DummyContextualizedEmbeddingFunction)


def _embed_queries(fn: Any, texts: list[str]) -> list[list[float]]:
    if callable(getattr(fn, "embed_queries", None)):
        return fn.embed_queries(texts)
    return [fn.embed_query(t) for t in texts]


def _make_embedding_adapter(fn: Any) -> Any:
    """Wrap a chunktuner embedding function as a RAGAS ``BaseRagasEmbedding``."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class _ChunktunerEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return _embed_queries(fn, [text])[0]

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return _embed_queries(fn, list(texts))

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_texts, list(texts))

    return _ChunktunerEmbeddings()


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run ``coro`` to completion, also from inside a running event loop (MCP tools)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _mean(values: list[float]) -> float | None:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else None


class RagasBridge:
    """Faithfulness and answer relevancy via the RAGAS 0.4 metrics collections."""

    def __init__(
        self,
        model: str,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        embedding_fn: object | None = None,
        llm: object | None = None,
        embeddings: object | None = None,
    ):
        """``llm`` / ``embeddings`` override the judge and the embedding adapter (tests)."""
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.embedding_fn = embedding_fn
        self._llm = llm
        self._embeddings = embeddings

    def build_llm(self) -> Any:
        """RAGAS judge LLM for ``self.model`` through LiteLLM (no network call)."""
        if self._llm is not None:
            return self._llm
        import instructor
        import litellm
        from ragas.llms.litellm_llm import LiteLLMStructuredLLM

        kwargs: dict[str, Any] = {"temperature": 0.0}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        self._llm = LiteLLMStructuredLLM(
            client=instructor.from_litellm(litellm.acompletion),
            model=self.model,
            provider="litellm",
            **kwargs,
        )
        return self._llm

    def _build_embeddings(self) -> Any | None:
        if self._embeddings is not None:
            return self._embeddings
        if is_dummy_embedding(self.embedding_fn):
            return None
        return _make_embedding_adapter(self.embedding_fn)

    def compute(
        self,
        questions: list[str],
        contexts: list[list[str]],
        answers: list[str],
        query_ids: list[str] | None = None,
    ) -> dict[str, float | None]:
        """Return mean faithfulness / answer relevancy, ``None`` where nothing could be scored."""
        if not ragas_installed():
            logger.warning(
                "RAGAS is not installed; skipping generation metrics. "
                "Install: uv add 'chunktuner[ragas]'"
            )
            return dict(_UNAVAILABLE)
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        ids = query_ids or [str(i) for i in range(len(questions))]
        try:
            llm = self.build_llm()
            faith = Faithfulness(llm=llm)
            emb = self._build_embeddings()
            relevancy = AnswerRelevancy(llm=llm, embeddings=emb) if emb is not None else None
        except Exception as exc:
            logger.warning("Could not set up RAGAS metrics (%s); skipping generation metrics", exc)
            return dict(_UNAVAILABLE)
        if relevancy is None:
            logger.warning(
                "answer_relevancy skipped: it needs a real embedding model "
                "(set embedding_model); faithfulness still runs"
            )

        async def _one(sem: asyncio.Semaphore, metric: Any, qid: str, **kw: Any) -> float:
            async with sem:
                try:
                    return float((await metric.ascore(**kw)).value)
                except Exception as exc:
                    logger.warning("%s failed for query %r: %s", metric.name, qid, exc)
                    return math.nan

        async def _all() -> tuple[list[float], list[float]]:
            sem = asyncio.Semaphore(_MAX_CONCURRENCY)
            f_tasks = [
                _one(sem, faith, qid, user_input=q, response=a, retrieved_contexts=c)
                for qid, q, c, a in zip(ids, questions, contexts, answers, strict=True)
            ]
            r_tasks = (
                [
                    _one(sem, relevancy, qid, user_input=q, response=a)
                    for qid, q, a in zip(ids, questions, answers, strict=True)
                ]
                if relevancy is not None
                else []
            )
            f = await asyncio.gather(*f_tasks)
            r = await asyncio.gather(*r_tasks)
            return list(f), list(r)

        f_vals, r_vals = _run_sync(_all())
        return {"faithfulness": _mean(f_vals), "answer_relevancy": _mean(r_vals)}
