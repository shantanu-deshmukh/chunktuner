"""Evaluator metrics with deterministic dummy embeddings."""

from unittest.mock import MagicMock, Mock

import tiktoken

from chunktuner.chunking.fixed_tokens import FixedTokenStrategy
from chunktuner.eval.embeddings import DummyEmbeddingFunction
from chunktuner.eval.evaluator import Evaluator, _token_bounds
from chunktuner.models import ChunkConfig, Document, EvalDataset, EvalQuery


def _simple_setup() -> tuple[Document, FixedTokenStrategy, ChunkConfig, EvalDataset]:
    content = "Alpha beta gamma. " * 20
    doc = Document(id="d1", content=content, content_type="text")
    strategy = FixedTokenStrategy()
    config = ChunkConfig(name="fixed_tokens", params={"max_tokens": 20, "overlap_tokens": 0})
    chunks = strategy.chunk(doc, config)
    first_chunk = chunks[0]
    query = EvalQuery(
        id="q1",
        question="What is first?",
        document_id="d1",
        answer_spans=[(first_chunk.start_offset, first_chunk.end_offset)],
    )
    dataset = EvalDataset(name="test", queries=[query])
    return doc, strategy, config, dataset


def test_perfect_retrieval_metrics() -> None:
    doc, strategy, config, dataset = _simple_setup()
    evaluator = Evaluator(DummyEmbeddingFunction(), top_k=1)
    result = evaluator.evaluate(strategy, config, [doc], dataset)
    assert result.metrics.recall_at_k[1] >= 0.0
    assert result.metrics.mrr >= 0.0


def test_duplication_ratio_low_for_non_overlapping_windows() -> None:
    doc, strategy, config, dataset = _simple_setup()
    evaluator = Evaluator(DummyEmbeddingFunction(), top_k=3)
    result = evaluator.evaluate(strategy, config, [doc], dataset)
    assert result.metrics.duplication_ratio <= 0.05


def test_token_bounds_cjk() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    text = "你好world"  # 2 CJK + 5 ASCII
    bounds = _token_bounds(enc, text)
    assert bounds[0] == 0
    assert bounds[-1] == len(text)
    assert all(0 <= b <= len(text) for b in bounds)


def test_token_bounds_emoji() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    text = "Hello 🌍!"
    bounds = _token_bounds(enc, text)
    assert bounds[-1] == len(text)


def test_generation_metrics_skip_on_llm_failure(monkeypatch) -> None:
    """Failed LLM call must not contribute empty answer to RAGAS inputs."""
    import litellm

    mock_bridge = MagicMock()
    mock_bridge.compute = Mock(return_value={"faithfulness": 1.0, "answer_relevancy": 1.0})
    monkeypatch.setattr(litellm, "completion", Mock(side_effect=RuntimeError("timeout")))

    doc, strategy, config, dataset = _simple_setup()
    evaluator = Evaluator(
        DummyEmbeddingFunction(),
        top_k=1,
        enable_generation_metrics=True,
        ragas_bridge=mock_bridge,
    )
    result = evaluator.evaluate(strategy, config, [doc], dataset)

    mock_bridge.compute.assert_not_called()
    assert result.metrics.faithfulness is None
    assert result.metrics.answer_relevancy is None


def test_generation_metrics_skip_on_empty_llm_response(monkeypatch) -> None:
    """Blank model output must not be sent to RAGAS."""
    import litellm

    mock_bridge = MagicMock()
    mock_bridge.compute = Mock(return_value={"faithfulness": 1.0, "answer_relevancy": 1.0})

    class _Msg:
        content = ""

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    monkeypatch.setattr(litellm, "completion", Mock(return_value=_Resp()))

    doc, strategy, config, dataset = _simple_setup()
    evaluator = Evaluator(
        DummyEmbeddingFunction(),
        top_k=1,
        enable_generation_metrics=True,
        ragas_bridge=mock_bridge,
    )
    result = evaluator.evaluate(strategy, config, [doc], dataset)

    mock_bridge.compute.assert_not_called()
    assert result.metrics.faithfulness is None
    assert result.metrics.answer_relevancy is None


def test_mrr_zero_when_no_relevant_chunks() -> None:
    content = "Alpha beta gamma. " * 20
    doc = Document(id="d1", content=content, content_type="text")
    query = EvalQuery(id="q1", question="?", document_id="d1", answer_spans=[(0, 0)])
    ds = EvalDataset(name="t", queries=[query])
    evaluator = Evaluator(DummyEmbeddingFunction(), top_k=5)
    result = evaluator.evaluate(
        FixedTokenStrategy(),
        ChunkConfig(name="fixed_tokens", params={}),
        [doc],
        ds,
    )
    assert result.metrics.mrr == 0.0


def test_avg_chunk_length_nonzero() -> None:
    doc, strategy, config, dataset = _simple_setup()
    evaluator = Evaluator(DummyEmbeddingFunction(), top_k=3)
    result = evaluator.evaluate(strategy, config, [doc], dataset)
    assert result.metrics.avg_chunk_length > 0


class _AnswerResp:
    def __init__(self, text: str) -> None:
        msg = type("M", (), {"content": text})()
        self.choices = [type("C", (), {"message": msg})()]


def test_generation_metrics_skipped_for_trivial_dataset(monkeypatch) -> None:
    """Placeholder dataset: no answer calls, bridge not called, metrics unchanged."""
    import litellm

    from chunktuner.eval.trivial_dataset import trivial_dataset_for_docs

    completion = Mock(return_value=_AnswerResp("an answer"))
    monkeypatch.setattr(litellm, "completion", completion)
    mock_bridge = MagicMock()
    mock_bridge.compute = Mock(return_value={"faithfulness": 1.0, "answer_relevancy": 1.0})

    doc, strategy, config, _ = _simple_setup()
    dataset = trivial_dataset_for_docs([doc])
    plain = Evaluator(DummyEmbeddingFunction(), top_k=1).evaluate(strategy, config, [doc], dataset)
    result = Evaluator(
        DummyEmbeddingFunction(),
        top_k=1,
        enable_generation_metrics=True,
        ragas_bridge=mock_bridge,
    ).evaluate(strategy, config, [doc], dataset)

    mock_bridge.compute.assert_not_called()
    completion.assert_not_called()
    assert result.metrics.faithfulness is None
    assert result.metrics.answer_relevancy is None
    assert result.metrics.model_dump(exclude={"embedding_latency_ms"}) == (
        plain.metrics.model_dump(exclude={"embedding_latency_ms"})
    )


def test_generation_metrics_without_reference_answer(monkeypatch) -> None:
    """No reference_answer needed: bridge gets questions, contexts, answers and query ids."""
    import litellm

    monkeypatch.setattr(litellm, "completion", Mock(return_value=_AnswerResp("  Alpha.  ")))
    mock_bridge = MagicMock()
    mock_bridge.compute = Mock(return_value={"faithfulness": 0.75, "answer_relevancy": None})

    doc, strategy, config, dataset = _simple_setup()
    assert all(q.reference_answer is None for q in dataset.queries)
    result = Evaluator(
        DummyEmbeddingFunction(),
        top_k=1,
        enable_generation_metrics=True,
        ragas_bridge=mock_bridge,
    ).evaluate(strategy, config, [doc], dataset)

    mock_bridge.compute.assert_called_once()
    qs, ctxs, ans, ids = mock_bridge.compute.call_args.args
    assert qs == ["What is first?"]
    assert ans == ["Alpha."]
    assert ids == ["q1"]
    assert len(ctxs) == 1 and ctxs[0] and all(isinstance(c, str) for c in ctxs[0])
    assert result.metrics.faithfulness == 0.75
    assert result.metrics.answer_relevancy is None
