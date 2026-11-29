"""Generation-metrics (answer + RAGAS judge) cost estimate; no API calls."""

import pytest

from chunktuner.eval.cost_estimator import (
    GENERATION_LLM_CALLS_PER_QUERY,
    CostEstimator,
    estimate_generation_metrics,
)
from chunktuner.models import Document

_GEN_FIELDS = (
    "generation_model",
    "generation_llm_calls",
    "generation_tokens",
    "generation_cost_usd",
)


def _docs(n: int) -> list[Document]:
    return [
        Document(id=f"d{i}", content="Some prose. " * 50, content_type="text") for i in range(n)
    ]


def test_calls_per_query_is_six() -> None:
    assert GENERATION_LLM_CALLS_PER_QUERY == 6


@pytest.mark.parametrize(("n_q", "n_cfg"), [(1, 1), (20, 3), (7, 9)])
def test_call_count(n_q: int, n_cfg: int) -> None:
    calls, tokens, usd = estimate_generation_metrics(n_q, n_cfg, "gpt-4o-mini")
    assert calls == 6 * n_q * n_cfg
    assert tokens > 0
    assert usd >= 0.0


def test_tokens_scale_linearly() -> None:
    _, one, _ = estimate_generation_metrics(1, 1, "gpt-4o-mini")
    _, many, _ = estimate_generation_metrics(4, 3, "gpt-4o-mini")
    assert many == 12 * one


def test_larger_context_budget_costs_more_tokens() -> None:
    _, small, _ = estimate_generation_metrics(5, 1, "m", context_budget_tokens=500)
    _, big, _ = estimate_generation_metrics(5, 1, "m", context_budget_tokens=4000)
    assert big > small


@pytest.mark.parametrize(("n_q", "n_cfg"), [(0, 3), (5, 0), (0, 0), (-1, 2)])
def test_zero_cases(n_q: int, n_cfg: int) -> None:
    assert estimate_generation_metrics(n_q, n_cfg, "gpt-4o-mini") == (0, 0, 0.0)


def test_cost_estimate_generation_fields_none_by_default() -> None:
    est = CostEstimator().estimate(_docs(2), ["fixed_tokens"], {}, "text-embedding-3-small")
    for field in _GEN_FIELDS:
        assert getattr(est, field) is None


def test_cost_estimate_generation_fields_set() -> None:
    grid = {"fixed_tokens": [{}, {}, {}]}
    est = CostEstimator().estimate(
        _docs(2),
        ["fixed_tokens"],
        grid,
        "text-embedding-3-small",
        generation_metrics=True,
        generation_model="gpt-4o-mini",
        generation_queries=10,
    )
    assert est.generation_model == "gpt-4o-mini"
    assert est.generation_llm_calls == 6 * 10 * 3
    assert est.generation_tokens and est.generation_tokens > 0
    assert est.generation_cost_usd is not None and est.generation_cost_usd >= 0.0


def test_generation_model_defaults_to_llm_model() -> None:
    est = CostEstimator().estimate(
        _docs(1),
        ["fixed_tokens"],
        {},
        "text-embedding-3-small",
        llm_model="some/judge",
        generation_metrics=True,
    )
    assert est.generation_model == "some/judge"


@pytest.mark.parametrize(
    ("n_docs", "qpd", "max_q", "expected_q"),
    [(2, 3, 50, 6), (40, 3, 50, 50), (5, 2, 8, 8), (0, 3, 50, 0)],
)
def test_default_generation_queries_rule(
    n_docs: int, qpd: int, max_q: int, expected_q: int
) -> None:
    """Default queries = min(max_queries, docs × questions_per_doc)."""
    est = CostEstimator().estimate(
        _docs(n_docs),
        ["fixed_tokens", "recursive_character"],
        {},
        "text-embedding-3-small",
        questions_per_doc=qpd,
        max_queries=max_q,
        generation_metrics=True,
        generation_model="gpt-4o-mini",
    )
    assert est.strategy_configs == 2
    assert est.generation_llm_calls == 6 * expected_q * 2


def test_explicit_generation_queries_overrides_default() -> None:
    est = CostEstimator().estimate(
        _docs(40),
        ["fixed_tokens"],
        {},
        "text-embedding-3-small",
        generation_metrics=True,
        generation_model="gpt-4o-mini",
        generation_queries=0,
    )
    assert est.generation_llm_calls == 0
    assert est.generation_tokens == 0
    assert est.generation_cost_usd == 0.0
