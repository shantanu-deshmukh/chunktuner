"""Dry-run cost and runtime estimates (no API calls)."""

import logging

from chunktuner.config import DEFAULT_LLM_MODEL, THROUGHPUT_API_TOKENS_PER_MIN
from chunktuner.models import CostEstimate, Document

logger = logging.getLogger(__name__)


class CostEstimator:
    """Heuristic token counts and USD estimates without calling embedding or LLM APIs.

    ``encoding_name`` is the tiktoken encoding used to count document tokens (the workspace
    ``tokenizer_encoding``; default ``cl100k_base``).
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name

    def estimate(
        self,
        docs: list[Document],
        strategies: list[str],
        param_grid: dict[str, list[dict]],
        embedding_model: str,
        *,
        generate_dataset: bool = True,
        avg_chunks_per_doc: float = 3.0,
        llm_tokens_per_query: int = 400,
        llm_model: str | None = None,
        questions_per_doc: int = 3,
        max_queries: int = 50,
        generation_metrics: bool = False,
        generation_model: str | None = None,
        generation_queries: int | None = None,
        context_budget_tokens: int = 2000,
    ) -> CostEstimate:
        """Heuristic token counts × strategy configs; USD from litellm when available.

        When ``generate_dataset`` is True and ``llm_model`` is given, the LLM line is computed
        by `estimate_dataset_generation` (same sampling as ``DatasetBuilder.build_from_docs``)
        and ``llm_model`` / ``llm_dataset_tokens`` are filled in; otherwise the legacy
        per-query heuristic is used and those fields stay ``None``.

        When ``generation_metrics`` is True, the ``generation_*`` fields hold the answer and
        judge LLM calls of `estimate_generation_metrics` for ``generation_queries`` queries
        (default: the dataset-generation budget, ``min(max_queries, docs × questions_per_doc)``)
        × every strategy config, priced for ``generation_model`` (default ``llm_model``).
        """
        doc_tokens = _sum_doc_tokens(docs, self.encoding_name)
        n_configs = sum(len(param_grid.get(s, [{}])) for s in strategies)
        if n_configs == 0:
            n_configs = len(strategies)

        est_chunks_total = len(docs) * avg_chunks_per_doc * n_configs
        # Heuristic: avg chunk ≈ 64 tokens (covers fixed_tokens/recursive defaults 256–1024 ÷ ~6
        # chunks), plus 32 tokens per query embedding per doc per config (2 queries/doc × 16
        # tok/question avg). These are conservative over-estimates; the max() floor below guards
        # under-estimation.
        embed_tokens = int(est_chunks_total * 64) + int(len(docs) * 32 * n_configs)
        embed_tokens = max(embed_tokens, doc_tokens * n_configs // 4)

        embed_cost = _embedding_cost_usd(embedding_model, embed_tokens)
        llm_cost = 0.0
        llm_dataset_tokens: int | None = None
        if generate_dataset and llm_model:
            llm_dataset_tokens, llm_cost = estimate_dataset_generation(
                docs,
                llm_model,
                questions_per_doc=questions_per_doc,
                max_queries=max_queries,
                encoding_name=self.encoding_name,
            )
        elif generate_dataset:
            q = max(1, len(docs) * 2)
            llm_cost = _llm_cost_usd(q * llm_tokens_per_query)

        wall = embed_tokens / THROUGHPUT_API_TOKENS_PER_MIN

        gen: dict[str, object] = {}
        if generation_metrics:
            gen_model = generation_model or llm_model or DEFAULT_LLM_MODEL
            n_q = (
                generation_queries
                if generation_queries is not None
                else min(max_queries, len(docs) * questions_per_doc)
            )
            calls, tokens, usd = estimate_generation_metrics(
                n_q, n_configs, gen_model, context_budget_tokens=context_budget_tokens
            )
            gen = {
                "generation_model": gen_model,
                "generation_llm_calls": calls,
                "generation_tokens": tokens,
                "generation_cost_usd": usd,
            }

        return CostEstimate(
            total_tokens=embed_tokens,
            embedding_cost_usd=round(embed_cost, 6),
            llm_cost_usd=round(llm_cost, 6),
            estimated_wall_time_min=round(wall, 3),
            strategy_configs=n_configs,
            llm_model=llm_model if llm_dataset_tokens is not None else None,
            llm_dataset_tokens=llm_dataset_tokens,
            **gen,
        )


# Mirrors ``DatasetBuilder.build_from_docs``: prompt = instructions + first 6000 chars of a doc.
_DATASET_PROMPT_OVERHEAD_TOKENS = 120
_DATASET_SNIPPET_CHARS = 6000
_DATASET_OUTPUT_TOKENS_PER_QUESTION = 100


def estimate_dataset_generation(
    docs: list[Document],
    llm_model: str,
    *,
    questions_per_doc: int = 3,
    max_queries: int = 50,
    encoding_name: str = "cl100k_base",
) -> tuple[int, float]:
    """Return ``(llm_tokens, usd)`` for LLM eval-dataset generation (no API calls).

    Uses the same doc budget as ``DatasetBuilder.build_from_docs``
    (``max_queries // questions_per_doc`` docs, one completion each). Pricing comes from
    litellm's model table when known, else a flat $0.15 / 1M tokens.
    """
    if not docs:
        return 0, 0.0
    budget = max(1, max_queries // max(1, questions_per_doc))
    n_docs = min(len(docs), budget)
    # Builder samples randomly; use the largest docs for a conservative upper bound.
    snippets = sorted((d.content[:_DATASET_SNIPPET_CHARS] for d in docs), key=len, reverse=True)
    in_tokens = sum(_count_tokens(s, encoding_name) for s in snippets[:n_docs])
    in_tokens += n_docs * _DATASET_PROMPT_OVERHEAD_TOKENS
    out_tokens = n_docs * questions_per_doc * _DATASET_OUTPUT_TOKENS_PER_QUESTION
    return in_tokens + out_tokens, round(_llm_model_cost_usd(llm_model, in_tokens, out_tokens), 6)


# Per query per strategy config: 1 answer call (``Evaluator._apply_generation_metrics``),
# 2 RAGAS faithfulness calls (statements, then NLI verdicts against the contexts) and
# 3 answer-relevancy calls (strictness=3). Prompt overheads are rough RAGAS template sizes.
GENERATION_LLM_CALLS_PER_QUERY = 6
_GEN_ANSWER_TOKENS = 150
_GEN_QUESTION_TOKENS = 30
_GEN_STATEMENT_PROMPT_TOKENS = 300
_GEN_NLI_PROMPT_TOKENS = 400
_GEN_RELEVANCY_PROMPT_TOKENS = 300
_GEN_STATEMENTS_TOKENS = 150
_GEN_VERDICTS_TOKENS = 200
_GEN_RELEVANCY_OUTPUT_TOKENS = 50


def estimate_generation_metrics(
    n_queries: int,
    n_configs: int,
    llm_model: str,
    *,
    context_budget_tokens: int = 2000,
) -> tuple[int, int, float]:
    """Return ``(llm_calls, llm_tokens, usd)`` for generation metrics (no API calls).

    Each query of each config costs `GENERATION_LLM_CALLS_PER_QUERY` LLM calls; the retrieved
    context (``context_budget_tokens``) is sent twice (answer + NLI). Answer relevancy also
    embeds 4 short texts per query with the run's embedding model (not priced here).
    """
    n = max(0, n_queries) * max(0, n_configs)
    if n == 0:
        return 0, 0, 0.0
    ans, q = _GEN_ANSWER_TOKENS, _GEN_QUESTION_TOKENS
    in_per_q = (
        (context_budget_tokens + q + 20)  # answer
        + (_GEN_STATEMENT_PROMPT_TOKENS + q + ans)  # statements
        + (_GEN_NLI_PROMPT_TOKENS + context_budget_tokens + _GEN_STATEMENTS_TOKENS)  # NLI
        + 3 * (_GEN_RELEVANCY_PROMPT_TOKENS + ans)  # answer relevancy
    )
    out_per_q = (
        ans + _GEN_STATEMENTS_TOKENS + _GEN_VERDICTS_TOKENS + 3 * _GEN_RELEVANCY_OUTPUT_TOKENS
    )
    in_tokens, out_tokens = n * in_per_q, n * out_per_q
    usd = round(_llm_model_cost_usd(llm_model, in_tokens, out_tokens), 6)
    return n * GENERATION_LLM_CALLS_PER_QUERY, in_tokens + out_tokens, usd


def _count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding(encoding_name).encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _llm_model_cost_usd(model: str, in_tokens: int, out_tokens: int) -> float:
    try:
        from litellm import model_cost

        info = model_cost.get(model, {})
        p_in = float(info.get("input_cost_per_token", 0) or 0)
        p_out = float(info.get("output_cost_per_token", 0) or 0)
        if p_in > 0 or p_out > 0:
            return in_tokens * p_in + out_tokens * p_out
    except Exception:
        pass
    return _llm_cost_usd(in_tokens + out_tokens)


def _sum_doc_tokens(docs: list[Document], encoding_name: str = "cl100k_base") -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding(encoding_name)
        return sum(len(enc.encode(d.content)) for d in docs)
    except Exception:
        logger.warning(
            "tiktoken unavailable; using character-count / 4 token estimate "
            "(highly inaccurate for CJK or dense code)."
        )
        return sum(max(1, len(d.content) // 4) for d in docs)


def _embedding_cost_usd(model: str, tokens: int) -> float:
    try:
        from litellm import model_cost

        info = model_cost.get(model, {})
        per_token = float(info.get("input_cost_per_token", 0) or 0)
        if per_token > 0:
            return tokens * per_token
    except Exception:
        pass
    return (tokens / 1_000_000.0) * 0.02


def _llm_cost_usd(tokens: int) -> float:
    return (tokens / 1_000_000.0) * 0.15
