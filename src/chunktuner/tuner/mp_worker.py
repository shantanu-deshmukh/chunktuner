"""Picklable entry point for ``ProcessPoolExecutor`` evaluation."""

from typing import Any


def build_embedding_backend(task: dict, embed_type: str) -> Any:
    """Rebuild an uncached embedding backend from `auto_tuner._embed_task_fields` output.

    ``embed_type`` is dummy|litellm|local; ``embed_contextual`` picks the contextualized
    variant. Dummy keeps its ``profile``; the others go through `embedding_from_spec`.
    """
    from chunktuner.eval.contextual_embeddings import DummyContextualizedEmbeddingFunction
    from chunktuner.eval.embeddings import DummyEmbeddingFunction, embedding_from_spec

    contextual = bool(task.get("embed_contextual", False))
    match embed_type:
        case "dummy":
            profile = task.get("profile", "dummy/test")
            if contextual:
                return DummyContextualizedEmbeddingFunction(profile)
            return DummyEmbeddingFunction(profile)
        case "litellm" | "local":
            model = task["embed_model"]
            spec = f"local:{model}" if embed_type == "local" else model
            return embedding_from_spec(
                spec,
                "contextualized" if contextual else "independent",
                api_base=task.get("embed_api_base"),
                api_key=task.get("embed_api_key"),
            )
        case _:
            raise ValueError(f"Unknown embed_type {embed_type!r} in parallel task")


def mp_evaluate_task(task: dict) -> dict:
    from pathlib import Path

    from chunktuner.cache.embedding_cache import EmbeddingCache
    from chunktuner.cache.wrapped_embeddings import (
        CachedContextualizedEmbeddingFunction,
        CachedEmbeddingFunction,
    )
    from chunktuner.chunking.bootstrap import build_full_registry
    from chunktuner.eval.evaluator import Evaluator
    from chunktuner.eval.rerankers import reranker_from_spec
    from chunktuner.eval.score_calculator import ScoreCalculator
    from chunktuner.models import ChunkConfig, Document, EvalDataset

    reg = build_full_registry(
        task.get("encoding", "cl100k_base"),
        llm_model=task.get("llm_answer_model"),
        llm_api_base=task.get("llm_api_base"),
        llm_api_key=task.get("llm_api_key"),
    )
    strategy_name = task["strategy_name"]
    if strategy_name not in reg.names():
        available = sorted(reg.names())
        raise ValueError(
            f"Strategy {strategy_name!r} is not available in this worker process "
            f"(optional dependency may be missing). Available: {available}"
        )
    strat = reg.get(strategy_name)
    cfg = ChunkConfig.model_validate(task["config"])
    docs = [Document.model_validate(x) for x in task["docs"]]
    ds = EvalDataset.model_validate(task["dataset"])
    embed_type = task.get("embed_type", "dummy")
    if embed_type == "cached":
        inner = build_embedding_backend(task, task.get("inner_embed_type", "dummy"))
        cache = EmbeddingCache(Path(task["cache_db_path"]), task["cache_model"])
        if task.get("embed_contextual", False):
            fn = CachedContextualizedEmbeddingFunction(inner, cache)
        else:
            fn = CachedEmbeddingFunction(inner, cache)
    else:
        fn = build_embedding_backend(task, embed_type)
    ev = Evaluator(
        fn,
        top_k=int(task.get("top_k", 5)),
        enable_generation_metrics=bool(task.get("enable_generation_metrics", False)),
        llm_answer_model=task.get("llm_answer_model"),
        llm_api_base=task.get("llm_api_base"),
        llm_api_key=task.get("llm_api_key"),
        retrieval_scope=task.get("retrieval_scope", "document"),
        encoding_name=task.get("encoding_name", "cl100k_base"),
        context_budget_tokens=int(task.get("context_budget_tokens", 2000)),
        batch_size=int(task.get("batch_size", 64)),
        retrieval_mode=task.get("retrieval_mode", "dense"),
        embedding_mode=task.get("embedding_mode", "independent"),
        reranker=reranker_from_spec(
            task.get("reranker_spec"),
            api_base=task.get("reranker_api_base"),
            api_key=task.get("reranker_api_key"),
        ),
        rerank_candidates=int(task.get("rerank_candidates", 20)),
    )
    ucw = task.get("user_custom_weights")
    scorer = ScoreCalculator(
        task["use_case"],
        custom_weights=ucw,
        retrieval_scope=task.get("score_retrieval_scope", "document"),
    )
    res = ev.evaluate(strat, cfg, docs, ds, scorer=scorer)
    return res.model_dump()
