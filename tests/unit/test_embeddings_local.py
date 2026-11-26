"""D12: local sentence-transformers embeddings, spec validation and backend dispatch."""

import sys
import types
from typing import Any

import numpy as np
import pytest

from chunktuner.eval.contextual_embeddings import (
    DummyContextualizedEmbeddingFunction,
    LateChunkingEmbeddingFunction,
    LiteLLMContextualizedEmbeddingFunction,
)
from chunktuner.eval.embeddings import (
    DummyEmbeddingFunction,
    LiteLLMEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
    embedding_from_spec,
    embedding_from_workspace,
    is_local_embedding_spec,
    validate_embedding_model_spec,
)


class _FastTok:
    is_fast = True

    def num_special_tokens_to_add(self) -> int:
        return 2


def _install_fake_st(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name_or_path: str, device: str | None = None) -> None:
            calls.append({"init": model_name_or_path, "device": device})
            self.tokenizer = _FastTok()
            self.max_seq_length = 128

        def encode(self, inputs: list[str], **kwargs: Any) -> np.ndarray:
            calls.append({"inputs": list(inputs), **kwargs})
            return np.array([[float(len(t)), 1.0] for t in inputs], dtype=np.float32)

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return calls


def test_sentence_transformer_embedding_function(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_st(monkeypatch)
    fn = SentenceTransformerEmbeddingFunction("org/m", device="cpu", batch_size=4)
    assert fn.profile_name == "local:org/m" and fn.model == "org/m"
    assert calls[0] == {"init": "org/m", "device": "cpu"}
    assert fn.embed_documents(["ab", "abcd"]) == [[2.0, 1.0], [4.0, 1.0]]
    enc = calls[-1]
    assert enc["inputs"] == ["ab", "abcd"]
    assert enc["prompt"] == "" and enc["batch_size"] == 4
    assert enc["show_progress_bar"] is False and enc["convert_to_numpy"] is True
    # Queries take the same path as documents.
    assert fn.embed_query("ab") == fn.embed_documents(["ab"])[0]
    assert fn.embed_documents([]) == []


def test_sentence_transformer_missing_extra_names_late(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="'late' extra"):
        SentenceTransformerEmbeddingFunction("m")


@pytest.mark.parametrize("spec", ["", "   ", "local", " local ", "local:", "local:  "])
def test_validate_embedding_model_spec_rejects(spec: str) -> None:
    with pytest.raises(ValueError):
        validate_embedding_model_spec(spec)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [(" local:org/m ", "local:org/m"), ("openai/text-embedding-3-small", None)],
)
def test_validate_embedding_model_spec_accepts(spec: str, expected: str | None) -> None:
    assert validate_embedding_model_spec(spec) == (expected or spec)


def test_is_local_embedding_spec() -> None:
    assert is_local_embedding_spec("local:org/m")
    assert is_local_embedding_spec(" local:org/m")
    assert not is_local_embedding_spec("openai/x")
    assert not is_local_embedding_spec(None)
    assert not is_local_embedding_spec("")


def test_embedding_from_spec_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch)
    monkeypatch.setitem(sys.modules, "litellm", types.ModuleType("litellm"))

    assert isinstance(embedding_from_spec(None), DummyEmbeddingFunction)
    assert isinstance(embedding_from_spec("openai/x", prefer_dummy=True), DummyEmbeddingFunction)
    assert isinstance(
        embedding_from_spec(None, "contextualized"), DummyContextualizedEmbeddingFunction
    )
    assert isinstance(
        embedding_from_spec("x", "contextualized", prefer_dummy=True),
        DummyContextualizedEmbeddingFunction,
    )

    local = embedding_from_spec("local:org/m")
    assert isinstance(local, SentenceTransformerEmbeddingFunction)
    assert local.profile_name == "local:org/m"
    late = embedding_from_spec("local:org/m", "contextualized")
    assert isinstance(late, LateChunkingEmbeddingFunction)
    assert late.profile_name == "local:org/m"

    hosted = embedding_from_spec("openai/x", api_base="http://b", api_key="k")
    assert isinstance(hosted, LiteLLMEmbeddingFunction)
    assert (hosted.api_base, hosted.api_key) == ("http://b", "k")
    ctx = embedding_from_spec("voyage/voyage-context-3", "contextualized", api_key="k")
    assert isinstance(ctx, LiteLLMContextualizedEmbeddingFunction)
    assert ctx.profile_name == "voyage/voyage-context-3" and ctx.api_key == "k"

    with pytest.raises(ValueError, match="needs a model id"):
        embedding_from_spec("local")
    with pytest.raises(ValueError, match="embedding_mode must be one of"):
        embedding_from_spec(None, "late")  # type: ignore[arg-type]


def test_embedding_from_workspace_is_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch)
    monkeypatch.setitem(sys.modules, "litellm", types.ModuleType("litellm"))
    assert isinstance(embedding_from_workspace(None), DummyEmbeddingFunction)
    assert isinstance(embedding_from_workspace("m", prefer_dummy=True), DummyEmbeddingFunction)
    assert isinstance(embedding_from_workspace("openai/x"), LiteLLMEmbeddingFunction)
    assert isinstance(embedding_from_workspace("local:org/m"), SentenceTransformerEmbeddingFunction)
