"""Parallel vs sequential AutoTuner parity."""

import sqlite3
import sys
import types
from pathlib import Path

import pytest

from chunktuner.cache.embedding_cache import EmbeddingCache
from chunktuner.cache.wrapped_embeddings import (
    CachedContextualizedEmbeddingFunction,
    CachedEmbeddingFunction,
)
from chunktuner.chunking.bootstrap import build_full_registry
from chunktuner.eval.contextual_embeddings import (
    DummyContextualizedEmbeddingFunction,
    LateChunkingEmbeddingFunction,
    LiteLLMContextualizedEmbeddingFunction,
)
from chunktuner.eval.embeddings import (
    DummyEmbeddingFunction,
    LiteLLMEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.rerankers import DummyReranker
from chunktuner.eval.score_calculator import ScoreCalculator
from chunktuner.ingestion.file_ingestor import FileIngestor
from chunktuner.tuner.auto_tuner import AutoTuner
from tests._extras import require_extra


@pytest.fixture
def fixture_docs(tmp_path: Path):
    for i in range(3):
        (tmp_path / f"doc{i}.txt").write_text("The quick brown fox. " * 100)
    return FileIngestor(root=tmp_path).ingest_dir(tmp_path)


def test_parallel_equals_sequential(fixture_docs) -> None:
    registry = build_full_registry()
    embedding_fn = DummyEmbeddingFunction()

    def make_tuner() -> AutoTuner:
        return AutoTuner(
            strategies=registry,
            evaluator=Evaluator(embedding_fn, top_k=3),
            scorer=ScoreCalculator(use_case="rag_qa"),
        )

    small_grid = {
        "fixed_tokens": [{"max_tokens": 64, "overlap_tokens": 0}],
        "recursive_character": [{"chunk_size_chars": 200, "chunk_overlap_chars": 0}],
    }

    result_seq = make_tuner().recommend(
        fixture_docs,
        use_case="rag_qa",
        strategies=["fixed_tokens", "recursive_character"],
        param_grid=small_grid,
        max_docs=3,
        parallel=False,
        baseline=False,
    )
    result_par = make_tuner().recommend(
        fixture_docs,
        use_case="rag_qa",
        strategies=["fixed_tokens", "recursive_character"],
        param_grid=small_grid,
        max_docs=3,
        parallel=True,
        max_workers=2,
        baseline=False,
    )

    assert len(result_seq.ranked) == len(result_par.ranked)
    assert result_seq.best.strategy_name == result_par.best.strategy_name
    for r_seq, r_par in zip(
        sorted(result_seq.ranked, key=lambda r: r.strategy_name),
        sorted(result_par.ranked, key=lambda r: r.strategy_name),
        strict=True,
    ):
        assert abs(r_seq.score - r_par.score) < 1e-6, (
            f"Score mismatch for {r_seq.strategy_name}: seq={r_seq.score}, par={r_par.score}"
        )


def test_parallel_warm_cache_matches_sequential_with_sqlite(fixture_docs, tmp_path: Path) -> None:
    """B4-1: optional warm_cache pre-embeds so workers reuse SQLite-backed vectors."""
    registry = build_full_registry()
    db_path = tmp_path / "embed_cache.sqlite"
    small_grid = {"fixed_tokens": [{"max_tokens": 64, "overlap_tokens": 0}]}
    rec_kw = {
        "use_case": "rag_qa",
        "strategies": ["fixed_tokens"],
        "param_grid": small_grid,
        "max_docs": 3,
        "baseline": False,
    }

    with EmbeddingCache(db_path, "dummy/test") as cache:
        embed_fn = CachedEmbeddingFunction(DummyEmbeddingFunction(), cache)
        tuner_seq = AutoTuner(
            strategies=registry,
            evaluator=Evaluator(embed_fn, top_k=3),
            scorer=ScoreCalculator(use_case="rag_qa"),
        )
        result_seq = tuner_seq.recommend(fixture_docs, **rec_kw, parallel=False)

    with EmbeddingCache(db_path, "dummy/test") as cache:
        embed_fn = CachedEmbeddingFunction(DummyEmbeddingFunction(), cache)
        tuner_par = AutoTuner(
            strategies=registry,
            evaluator=Evaluator(embed_fn, top_k=3),
            scorer=ScoreCalculator(use_case="rag_qa"),
        )
        result_par = tuner_par.recommend(
            fixture_docs,
            **rec_kw,
            parallel=True,
            max_workers=2,
            warm_cache=True,
        )

    assert result_seq.best.strategy_name == result_par.best.strategy_name
    assert abs(result_seq.best.score - result_par.best.score) < 1e-6


def test_parallel_equals_sequential_corpus_scope(tmp_path: Path) -> None:
    """retrieval_scope reaches the worker's Evaluator and ScoreCalculator (mp_worker path)."""
    for i, topic in enumerate(["apples", "rivers", "stars"]):
        (tmp_path / f"d{i}.txt").write_text(f"Sentence about {topic} number {i}. " * 60)
    docs = FileIngestor(root=tmp_path).ingest_dir(tmp_path)
    registry = build_full_registry()

    def make_tuner() -> AutoTuner:
        return AutoTuner(
            strategies=registry,
            evaluator=Evaluator(DummyEmbeddingFunction(), retrieval_scope="corpus"),
            scorer=ScoreCalculator("search", retrieval_scope="corpus"),
        )

    grid = {"fixed_tokens": [{"max_tokens": 32, "overlap_tokens": 0}]}
    kw = {"strategies": ["fixed_tokens"], "param_grid": grid, "baseline": False}
    seq = make_tuner().recommend(docs, "search", **kw)
    par = make_tuner().recommend(docs, "search", parallel=True, max_workers=2, **kw)
    assert [r.score for r in seq.ranked] == pytest.approx([r.score for r in par.ranked])
    corp = ScoreCalculator("search", retrieval_scope="corpus")
    for r in par.ranked:
        assert r.score == pytest.approx(corp.score(r.metrics))


class _InlinePool:
    """Stand-in for ProcessPoolExecutor: runs tasks in-process and records them."""

    tasks: list[dict] = []

    def __init__(self, max_workers: int | None = None) -> None:
        pass

    def __enter__(self) -> "_InlinePool":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def submit(self, fn, task):  # type: ignore[no-untyped-def]
        from concurrent.futures import Future

        _InlinePool.tasks.append(task)
        fut: Future = Future()
        fut.set_result(fn(task))
        return fut


@pytest.mark.parametrize("encoding", [None, "o200k_base"])
def test_parallel_tasks_carry_encoding(fixture_docs, monkeypatch, encoding) -> None:
    import chunktuner.tuner.auto_tuner as auto_tuner_mod

    monkeypatch.setattr(auto_tuner_mod, "ProcessPoolExecutor", _InlinePool)
    _InlinePool.tasks = []
    kw = {} if encoding is None else {"encoding_name": encoding}
    tuner = AutoTuner(
        build_full_registry(),
        Evaluator(DummyEmbeddingFunction(), top_k=3),
        ScoreCalculator(use_case="rag_qa"),
        **kw,
    )
    rec = tuner.recommend(
        fixture_docs,
        use_case="rag_qa",
        strategies=["fixed_tokens"],
        param_grid={"fixed_tokens": [{"max_tokens": 64, "overlap_tokens": 0}]},
        parallel=True,
        baseline=False,
    )
    assert rec.ranked
    assert _InlinePool.tasks
    assert {t["encoding"] for t in _InlinePool.tasks} == {encoding or "cl100k_base"}


def _topic_docs(tmp_path: Path, text: str = "Sentence about {topic} number {i}. ") -> list:
    for i, topic in enumerate(["apples", "rivers", "stars"]):
        (tmp_path / f"d{i}.txt").write_text(text.format(topic=topic, i=i) * 60)
    return FileIngestor(root=tmp_path).ingest_dir(tmp_path)


def _assert_parallel_matches_sequential(docs, make_evaluator, monkeypatch=None) -> list[dict]:
    """Run a tiny grid sequentially and via the worker; metrics and scores must match."""
    registry = build_full_registry()

    def make_tuner() -> AutoTuner:
        return AutoTuner(registry, make_evaluator(), ScoreCalculator("rag_qa"))

    grid = {
        "fixed_tokens": [{"max_tokens": 32, "overlap_tokens": 0}],
        "recursive_character": [{"chunk_size_chars": 150, "chunk_overlap_chars": 0}],
    }
    kw = {"strategies": list(grid), "param_grid": grid, "baseline": False}
    seq = make_tuner().recommend(docs, "rag_qa", **kw)
    _InlinePool.tasks = []
    if monkeypatch is not None:
        import chunktuner.tuner.auto_tuner as auto_tuner_mod

        monkeypatch.setattr(auto_tuner_mod, "ProcessPoolExecutor", _InlinePool)
    par = make_tuner().recommend(docs, "rag_qa", parallel=True, max_workers=2, **kw)
    by_name_seq = {r.strategy_name: r for r in seq.ranked}
    by_name_par = {r.strategy_name: r for r in par.ranked}
    assert by_name_seq.keys() == by_name_par.keys()
    for name, r_seq in by_name_seq.items():
        r_par = by_name_par[name]
        assert r_seq.score == pytest.approx(r_par.score), name
        m_seq, m_par = (
            {k: v for k, v in r.metrics.model_dump().items() if "latency" not in k}
            for r in (r_seq, r_par)
        )
        assert m_seq == m_par, name
    return list(_InlinePool.tasks)


def test_parallel_equals_sequential_bm25(tmp_path: Path) -> None:
    """D17: retrieval_mode="bm25" reaches the worker's Evaluator."""
    require_extra("bm25", "bm25s")
    docs = _topic_docs(tmp_path)
    _assert_parallel_matches_sequential(
        docs, lambda: Evaluator(DummyEmbeddingFunction(), top_k=3, retrieval_mode="bm25")
    )


def test_parallel_equals_sequential_hybrid_rerank(tmp_path: Path) -> None:
    """D17: retrieval_mode="hybrid" plus a DummyReranker survive the worker round-trip."""
    require_extra("bm25", "bm25s")
    docs = _topic_docs(tmp_path)
    _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyEmbeddingFunction(),
            top_k=3,
            retrieval_mode="hybrid",
            reranker=DummyReranker(),
            rerank_candidates=4,
        ),
    )


def test_parallel_equals_sequential_o200k_evaluator(tmp_path: Path) -> None:
    """D27: the worker Evaluator counts tokens with the parent's encoding, not cl100k_base."""
    docs = _topic_docs(tmp_path, "Die Quantenchromodynamik über {topic} beschreibt Gluonen {i}. ")
    _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyEmbeddingFunction(), top_k=3, encoding_name="o200k_base", context_budget_tokens=300
        ),
    )


def test_parallel_tasks_carry_evaluator_fields(tmp_path: Path, monkeypatch) -> None:
    """Task dicts serialise retrieval mode, reranker, encoding, budget and batch size."""
    docs = _topic_docs(tmp_path)
    tasks = _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyEmbeddingFunction(),
            top_k=3,
            encoding_name="o200k_base",
            context_budget_tokens=300,
            batch_size=7,
            reranker=DummyReranker(),
            rerank_candidates=5,
        ),
        monkeypatch,
    )
    assert tasks
    for t in tasks:
        assert t["retrieval_mode"] == "dense"
        assert t["reranker_spec"] == "dummy"
        assert "reranker_api_key" not in t
        assert t["rerank_candidates"] == 5
        assert t["encoding_name"] == "o200k_base"
        assert t["encoding"] == "cl100k_base"
        assert t["context_budget_tokens"] == 300
        assert t["batch_size"] == 7


def test_parallel_task_defaults(fixture_docs, monkeypatch) -> None:
    """Default Evaluator: worker fields match the Evaluator defaults (no behaviour change)."""
    import chunktuner.tuner.auto_tuner as auto_tuner_mod

    monkeypatch.setattr(auto_tuner_mod, "ProcessPoolExecutor", _InlinePool)
    _InlinePool.tasks = []
    AutoTuner(
        build_full_registry(), Evaluator(DummyEmbeddingFunction()), ScoreCalculator("rag_qa")
    ).recommend(
        fixture_docs,
        "rag_qa",
        strategies=["fixed_tokens"],
        param_grid={"fixed_tokens": [{"max_tokens": 64, "overlap_tokens": 0}]},
        parallel=True,
        baseline=False,
    )
    assert _InlinePool.tasks
    for t in _InlinePool.tasks:
        assert t["retrieval_mode"] == "dense"
        assert t["reranker_spec"] is None
        assert t["rerank_candidates"] == 20
        assert t["encoding_name"] == "cl100k_base"
        assert t["context_budget_tokens"] == 2000
        assert t["batch_size"] == 64


def test_rerank_task_fields_litellm_round_trip() -> None:
    from chunktuner.eval.rerankers import LiteLLMReranker, reranker_from_spec
    from chunktuner.tuner.auto_tuner import _rerank_task_fields

    assert _rerank_task_fields(None) == {"reranker_spec": None}
    fields = _rerank_task_fields(
        LiteLLMReranker("cohere/rerank-v3.5", api_base="http://x", api_key="k")
    )
    assert fields == {
        "reranker_spec": "cohere/rerank-v3.5",
        "reranker_api_base": "http://x",
        "reranker_api_key": "k",
    }
    rebuilt = reranker_from_spec(
        fields["reranker_spec"],
        api_base=fields["reranker_api_base"],
        api_key=fields["reranker_api_key"],
    )
    assert isinstance(rebuilt, LiteLLMReranker)
    assert (rebuilt.model, rebuilt.api_base, rebuilt.api_key) == (
        "cohere/rerank-v3.5",
        "http://x",
        "k",
    )


def test_parallel_equals_sequential_contextualized(tmp_path: Path, monkeypatch) -> None:
    """D12: embedding_mode="contextualized" with a contextualized Dummy reaches the worker."""
    docs = _topic_docs(tmp_path)
    tasks = _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyContextualizedEmbeddingFunction(), top_k=3, embedding_mode="contextualized"
        ),
        monkeypatch,
    )
    assert tasks
    for t in tasks:
        assert t["embedding_mode"] == "contextualized"
        assert t["embed_type"] == "dummy" and t["embed_contextual"] is True


def test_parallel_equals_sequential_contextualized_process_pool(tmp_path: Path) -> None:
    """D12: same as above through a real process pool (no monkeypatched executor)."""
    docs = _topic_docs(tmp_path)
    _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyContextualizedEmbeddingFunction("dummy/ctx"),
            top_k=3,
            embedding_mode="contextualized",
        ),
    )


def test_parallel_equals_sequential_contextualized_hybrid_rerank(tmp_path: Path) -> None:
    """D12: contextualized + hybrid + DummyReranker survive the worker round-trip."""
    require_extra("bm25", "bm25s")
    docs = _topic_docs(tmp_path)
    _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            DummyContextualizedEmbeddingFunction(),
            top_k=3,
            retrieval_mode="hybrid",
            embedding_mode="contextualized",
            reranker=DummyReranker(),
            rerank_candidates=4,
        ),
    )


def test_parallel_warm_cache_contextualized_sqlite(tmp_path: Path) -> None:
    """D12: warm_cache pre-embeds chunk groups through the contextualized SQLite cache."""
    (tmp_path / "docs").mkdir()
    docs = _topic_docs(tmp_path / "docs")
    db = tmp_path / "cache" / "emb.sqlite"
    _assert_parallel_matches_sequential(
        docs,
        lambda: Evaluator(
            CachedContextualizedEmbeddingFunction(
                DummyContextualizedEmbeddingFunction(), EmbeddingCache(db, "dummy/test")
            ),
            top_k=3,
            embedding_mode="contextualized",
        ),
    )
    registry = build_full_registry()
    tuner = AutoTuner(
        registry,
        Evaluator(
            CachedContextualizedEmbeddingFunction(
                DummyContextualizedEmbeddingFunction(), EmbeddingCache(db, "dummy/test")
            ),
            top_k=3,
            embedding_mode="contextualized",
        ),
        ScoreCalculator("rag_qa"),
    )
    rec = tuner.recommend(
        docs,
        "rag_qa",
        strategies=["fixed_tokens"],
        param_grid={"fixed_tokens": [{"max_tokens": 32, "overlap_tokens": 0}]},
        baseline=False,
        parallel=True,
        max_workers=2,
        warm_cache=True,
    )
    assert rec.ranked
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] > 0


def test_parallel_task_defaults_embedding_mode(fixture_docs, monkeypatch) -> None:
    """Default Evaluator sends embedding_mode="independent" and a plain dummy backend."""
    import chunktuner.tuner.auto_tuner as auto_tuner_mod

    monkeypatch.setattr(auto_tuner_mod, "ProcessPoolExecutor", _InlinePool)
    _InlinePool.tasks = []
    AutoTuner(
        build_full_registry(), Evaluator(DummyEmbeddingFunction()), ScoreCalculator("rag_qa")
    ).recommend(
        fixture_docs,
        "rag_qa",
        strategies=["fixed_tokens"],
        param_grid={"fixed_tokens": [{"max_tokens": 64, "overlap_tokens": 0}]},
        parallel=True,
        baseline=False,
    )
    assert _InlinePool.tasks
    for t in _InlinePool.tasks:
        assert t["embedding_mode"] == "independent"
        assert t["embed_type"] == "dummy"
        assert t["profile"] == "dummy/test"
        assert t["embed_contextual"] is False


class _FastTok:
    is_fast = True

    def num_special_tokens_to_add(self) -> int:
        return 2


def _install_fake_st(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSentenceTransformer:
        def __init__(self, model_name_or_path: str, device: str | None = None) -> None:
            self.tokenizer = _FastTok()
            self.max_seq_length = 128

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)


def _round_trip(fn: object) -> tuple[dict, object]:
    from chunktuner.tuner.auto_tuner import _embed_task_fields
    from chunktuner.tuner.mp_worker import build_embedding_backend

    fields = _embed_task_fields(fn)
    if fields["embed_type"] == "cached":
        return fields, build_embedding_backend(fields, fields["inner_embed_type"])
    return fields, build_embedding_backend(fields, fields["embed_type"])


@pytest.mark.parametrize(
    ("cls", "contextual"),
    [(SentenceTransformerEmbeddingFunction, False), (LateChunkingEmbeddingFunction, True)],
)
def test_embed_task_fields_local_round_trip(monkeypatch, cls, contextual: bool) -> None:
    _install_fake_st(monkeypatch)
    fields, rebuilt = _round_trip(cls("org/m"))
    assert fields == {"embed_type": "local", "embed_contextual": contextual, "embed_model": "org/m"}
    assert type(rebuilt) is cls
    assert rebuilt.profile_name == "local:org/m"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("cls", "contextual"),
    [(LiteLLMEmbeddingFunction, False), (LiteLLMContextualizedEmbeddingFunction, True)],
)
def test_embed_task_fields_litellm_round_trip(cls, contextual: bool) -> None:
    fields, rebuilt = _round_trip(cls("voyage/voyage-context-3", api_base="http://x", api_key="k"))
    assert fields == {
        "embed_type": "litellm",
        "embed_contextual": contextual,
        "embed_model": "voyage/voyage-context-3",
        "embed_api_base": "http://x",
        "embed_api_key": "k",
    }
    assert type(rebuilt) is cls
    assert (rebuilt.model, rebuilt.api_base, rebuilt.api_key) == (  # type: ignore[attr-defined]
        "voyage/voyage-context-3",
        "http://x",
        "k",
    )


def test_embed_task_fields_dummy_contextualized_profile_round_trip() -> None:
    fields, rebuilt = _round_trip(DummyContextualizedEmbeddingFunction("dummy/ctx"))
    assert fields == {"embed_type": "dummy", "embed_contextual": True, "profile": "dummy/ctx"}
    assert type(rebuilt) is DummyContextualizedEmbeddingFunction
    assert rebuilt.profile_name == "dummy/ctx"  # type: ignore[attr-defined]


def test_embed_task_fields_cached_contextualized_round_trip(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb.sqlite", "voyage/voyage-context-3")
    fn = CachedContextualizedEmbeddingFunction(
        LiteLLMContextualizedEmbeddingFunction("voyage/voyage-context-3", api_key="k"), cache
    )
    fields, inner = _round_trip(fn)
    assert fields["embed_type"] == "cached"
    assert fields["inner_embed_type"] == "litellm"
    assert fields["embed_contextual"] is True
    assert fields["embed_model"] == "voyage/voyage-context-3"
    assert fields["embed_api_key"] == "k"
    assert fields["cache_db_path"] == str(cache.db_path)
    assert fields["cache_model"] == "voyage/voyage-context-3"
    assert type(inner) is LiteLLMContextualizedEmbeddingFunction


def test_embed_task_fields_cached_dummy_keeps_legacy_keys(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb.sqlite", "dummy/test")
    fields, inner = _round_trip(CachedEmbeddingFunction(DummyEmbeddingFunction("dummy/p"), cache))
    assert fields["embed_type"] == "cached"
    assert fields["inner_embed_type"] == "dummy"
    assert fields["profile"] == "dummy/p"
    assert fields["embed_contextual"] is False
    assert type(inner) is DummyEmbeddingFunction


def test_embed_task_fields_unknown_class_raises() -> None:
    from chunktuner.tuner.auto_tuner import _embed_task_fields

    class MyEmbeddings:
        profile_name = "custom"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0]

    with pytest.raises(ValueError, match="MyEmbeddings"):
        _embed_task_fields(MyEmbeddings())
    cache_less = CachedEmbeddingFunction.__new__(CachedEmbeddingFunction)
    with pytest.raises(ValueError, match="CachedEmbeddingFunction"):
        _embed_task_fields(cache_less)


def test_parallel_progress_counts_every_config(fixture_docs) -> None:
    events: list[tuple[int, int]] = []
    tuner = AutoTuner(
        build_full_registry(), Evaluator(DummyEmbeddingFunction()), ScoreCalculator("rag_qa")
    )
    rec = tuner.recommend(
        fixture_docs,
        "rag_qa",
        strategies=["fixed_tokens"],
        parallel=True,
        max_workers=2,
        progress=lambda d, t, m: events.append((d, t)),
    )
    assert len(rec.ranked) == 9
    assert events == [(i, 9) for i in range(1, 10)]
