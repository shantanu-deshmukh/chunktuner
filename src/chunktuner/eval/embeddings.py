"""Embedding backends — dummy for tests, local sentence-transformers, LiteLLM for live runs."""

import hashlib
from typing import Any

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

from chunktuner.models import EmbeddingMode

_DIM = 256

_LOCAL_PREFIX = "local:"
_LOCAL_SPEC = "local"
_EMBEDDING_MODES: tuple[str, ...] = ("independent", "contextualized")

SENTENCE_TRANSFORMERS_MISSING = (
    "Local embeddings need the optional 'late' extra (sentence-transformers): "
    "uv add 'chunktuner[late]' or pip install 'chunktuner[late]'"
)


def _hash_vec(text: str, seed: int = 0) -> list[float]:
    out: list[float] = []
    cur = f"{seed}:{text}".encode()
    while len(out) < _DIM:
        cur = hashlib.sha256(cur).digest()
        for i in range(0, 32, 4):
            out.append(int.from_bytes(cur[i : i + 4], "little") / 2**32)
            if len(out) >= _DIM:
                break
    raw = np.array(out[:_DIM], dtype=np.float64)
    raw = raw / (float(np.linalg.norm(raw)) + 1e-9)
    return raw.tolist()


class DummyEmbeddingFunction:
    """Deterministic pseudo-embeddings for unit tests (no network)."""

    def __init__(self, profile_name: str = "dummy/test"):
        self.profile_name = profile_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hash_vec(t, 0) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hash_vec(text, 1)


class LiteLLMEmbeddingFunction:
    """LiteLLM-backed embeddings (calls provider APIs)."""

    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ):
        import litellm

        self._litellm = litellm
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.profile_name = model

    def _provider_kwargs(self) -> dict[str, str]:
        kw: dict[str, str] = {}
        if self.api_base:
            kw["api_base"] = self.api_base
        if self.api_key:
            kw["api_key"] = self.api_key
        return kw

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=4, max=60))
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._litellm.embedding(model=self.model, input=texts, **self._provider_kwargs())
        data = sorted(resp["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=4, max=60))
    def embed_query(self, text: str) -> list[float]:
        resp = self._litellm.embedding(model=self.model, input=[text], **self._provider_kwargs())
        return list(resp["data"][0]["embedding"])


class SentenceTransformerEmbeddingFunction:
    """Local sentence-transformers embeddings (downloads the model on first use).

    Documents and queries are both encoded with ``prompt=""`` (no model-default prompt), so
    queries embedded via ``embed_documents`` and ``embed_query`` get identical vectors.
    """

    def __init__(self, model_id: str, *, device: str | None = None, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(SENTENCE_TRANSFORMERS_MISSING) from exc
        self.model = model_id
        self.batch_size = batch_size
        self._st: Any = SentenceTransformer(model_id, device=device)
        self.profile_name = f"{_LOCAL_PREFIX}{model_id}"

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        arr = self._st.encode(
            texts,
            prompt="",
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in np.asarray(arr, dtype=np.float64)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


def validate_embedding_model_spec(spec: str) -> str:
    """Check an embedding model spec without importing any backend; returns it stripped.

    Valid specs: ``local:<model id>`` (sentence-transformers) or a LiteLLM model string. A bare
    ``local`` (or ``local:`` with no id) is rejected: there is no default local model.
    """
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Embedding model spec must not be empty or whitespace")
    if cleaned == _LOCAL_SPEC or (
        cleaned.startswith(_LOCAL_PREFIX) and not cleaned[len(_LOCAL_PREFIX) :].strip()
    ):
        raise ValueError(
            "Embedding model spec 'local' needs a model id, e.g. 'local:<hugging face model id>'"
        )
    return cleaned


def is_local_embedding_spec(spec: str | None) -> bool:
    """True when ``spec`` selects a local sentence-transformers model (``local:<id>``)."""
    return spec is not None and spec.strip().startswith(_LOCAL_PREFIX)


def embedding_from_spec(
    model: str | None,
    mode: EmbeddingMode = "independent",
    *,
    prefer_dummy: bool = False,
    api_base: str | None = None,
    api_key: str | None = None,
) -> Any:
    """Build the embedding backend for ``model`` and ``mode``.

    ``model`` unset (or ``prefer_dummy``) gives a Dummy; ``local:<id>`` gives a
    sentence-transformers backend (plain encode when independent, late chunking when
    contextualized); any other string goes to LiteLLM (nested-list input when contextualized).
    """
    if mode not in _EMBEDDING_MODES:
        raise ValueError(
            f"embedding_mode must be one of {', '.join(_EMBEDDING_MODES)}; got {mode!r}"
        )
    contextual = mode == "contextualized"
    if prefer_dummy or not model:
        if contextual:
            from chunktuner.eval.contextual_embeddings import (
                DummyContextualizedEmbeddingFunction,
            )

            return DummyContextualizedEmbeddingFunction()
        return DummyEmbeddingFunction()
    cleaned = validate_embedding_model_spec(model)
    if cleaned.startswith(_LOCAL_PREFIX):
        model_id = cleaned[len(_LOCAL_PREFIX) :].strip()
        if contextual:
            from chunktuner.eval.contextual_embeddings import LateChunkingEmbeddingFunction

            return LateChunkingEmbeddingFunction(model_id)
        return SentenceTransformerEmbeddingFunction(model_id)
    if contextual:
        from chunktuner.eval.contextual_embeddings import LiteLLMContextualizedEmbeddingFunction

        return LiteLLMContextualizedEmbeddingFunction(cleaned, api_base=api_base, api_key=api_key)
    return LiteLLMEmbeddingFunction(cleaned, api_base=api_base, api_key=api_key)


def embedding_from_workspace(
    model: str | None,
    *,
    prefer_dummy: bool = False,
    api_base: str | None = None,
    api_key: str | None = None,
) -> Any:
    """Independent-mode backend for ``model`` (see `embedding_from_spec`)."""
    return embedding_from_spec(
        model, "independent", prefer_dummy=prefer_dummy, api_base=api_base, api_key=api_key
    )
