"""Application configuration, tokenizer profile, and score weight defaults."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from chunktuner.models import EmbeddingMode, RetrievalMode, UseCase

# Default tiktoken encoding (GPT-4 / cl100k family)
DEFAULT_TOKENIZER_ENCODING = "cl100k_base"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_EMBED_BATCH_SIZE = 64
DEFAULT_TOP_K = 5
DEFAULT_CONTEXT_BUDGET_TOKENS = 2000

# Rough throughput for wall-time estimates (tokens per minute)
THROUGHPUT_LOCAL_TOKENS_PER_MIN = 500_000
THROUGHPUT_API_TOKENS_PER_MIN = 200_000


class WorkspaceConfig(BaseModel):
    """Shape of `.autochunk.yaml` (user workspace)."""

    version: int = 1
    embedding_model: str | None = None
    llm_model: str = DEFAULT_LLM_MODEL
    api_base: str | None = None
    api_key: str | None = None
    use_case: UseCase = "rag_qa"
    max_docs: int = 100
    max_tokens_per_run: int = 250_000
    top_k: int = DEFAULT_TOP_K
    cache_dir: str = "~/.cache/chunktuner"
    log_level: str = "INFO"
    strip_patterns: list[str] = Field(default_factory=list)
    tokenizer_encoding: str = DEFAULT_TOKENIZER_ENCODING
    retrieval_mode: RetrievalMode = "dense"
    reranker: str | None = None
    embedding_mode: EmbeddingMode = "independent"
    generation_metrics: bool = False

    @field_validator("embedding_model")
    @classmethod
    def _check_embedding_model(cls, value: str | None) -> str | None:
        # Imported here: ``chunktuner.eval`` imports this module, so a top-level import is a
        # cycle that made ``chunking.agentic`` (which imports config) fail to register.
        from chunktuner.eval.embeddings import validate_embedding_model_spec

        return None if value is None else validate_embedding_model_spec(value)

    @field_validator("reranker")
    @classmethod
    def _check_reranker(cls, value: str | None) -> str | None:
        from chunktuner.eval.rerankers import validate_reranker_spec

        return None if value is None else validate_reranker_spec(value)


def load_workspace_config(path: Path | None) -> WorkspaceConfig:
    if path is None or not path.is_file():
        return WorkspaceConfig()
    raw = yaml.safe_load(path.read_text()) or {}
    return WorkspaceConfig.model_validate(raw)


def resolve_provider_config(ws: WorkspaceConfig) -> tuple[str | None, str | None]:
    """Return ``(api_base, api_key)`` from workspace config with env var fallback.

    Priority: workspace fields ``api_base`` / ``api_key``, then ``CHUNKTUNER_API_BASE`` /
    ``CHUNKTUNER_API_KEY`` environment variables.
    """
    api_base = ws.api_base or os.environ.get("CHUNKTUNER_API_BASE") or None
    api_key = ws.api_key or os.environ.get("CHUNKTUNER_API_KEY") or None
    return api_base, api_key


def default_cache_dir() -> Path:
    override = os.environ.get("CHUNKTUNER_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "chunktuner"


def workspace_cache_dir(ws: WorkspaceConfig) -> Path:
    """Cache directory for ``ws`` (same rule as ``chunk-tune cache stats|clear``)."""
    return Path(ws.cache_dir).expanduser() if ws.cache_dir else default_cache_dir()


def score_profile_weights(use_case: str) -> dict[str, float]:
    """Default metric weights for each use-case profile.

    All keys must correspond to EvalMetrics fields that are already on a
    0–1 scale (token_recall, mrr, token_iou, duplication_ratio), plus
    recall_at_1, which ScoreCalculator reads from recall_at_k[1].
    Generation metrics (faithfulness, answer_relevancy) are report-only: no
    default profile weights them, but custom weights may.  Raw token-count
    fields such as avg_tokens_per_query,
    avg_chunk_length, and chunk_length_std are available on EvalMetrics for
    inspection but are not included here.
    """
    profiles: dict[str, dict[str, float]] = {
        "rag_qa": {
            "token_recall": 0.45,
            "mrr": 0.30,
            "token_iou": 0.15,
            "duplication_ratio": -0.10,
        },
        "search": {
            "recall_at_1": 0.50,
            "mrr": 0.35,
            "duplication_ratio": -0.15,
        },
        "summarization": {
            "token_recall": 0.60,
            "token_iou": 0.20,
            "duplication_ratio": -0.20,
        },
        "code_assist": {
            "token_recall": 0.50,
            "mrr": 0.35,
            "duplication_ratio": -0.15,
        },
    }
    return dict(profiles.get(use_case, profiles["rag_qa"]))


def default_init_yaml() -> dict[str, Any]:
    return {
        "version": 1,
        # embedding_model: null → DummyEmbeddingFunction (free). Set to any LiteLLM model id,
        # e.g. text-embedding-3-small (OpenAI), gemini/gemini-embedding-001 (Google),
        # or openai/<id> for local servers (LM Studio, Ollama, vLLM), or local:<hf-id> for
        # local sentence-transformers (extra 'late'; downloads a Hugging Face model).
        "embedding_model": None,
        # llm_model: used for agentic chunking and generation metrics only.
        # Alternatives: claude-haiku-5-5 (Anthropic), gemini/gemini-3.8-flash (Google),
        # openai/<id> for local servers.
        "llm_model": DEFAULT_LLM_MODEL,
        "api_base": None,
        "use_case": "rag_qa",
        "max_docs": 100,
        "max_tokens_per_run": 250_000,
        "top_k": DEFAULT_TOP_K,
        "cache_dir": str(Path.home() / ".cache" / "chunktuner"),
        "log_level": "INFO",
        "strip_patterns": [],
        # retrieval_mode: dense (embeddings), bm25 (lexical, no embedding calls; needs the
        # bm25 extra) or hybrid (dense + BM25 fused with reciprocal rank fusion).
        "retrieval_mode": "dense",
        # reranker: null → no reranking. dummy (free, tests), local / local:<hf-id>
        # (cross-encoder; late extra; downloads a Hugging Face model), or a LiteLLM rerank
        # model string, e.g. cohere/rerank-english-v3.0 (paid API; key from provider env vars).
        "reranker": None,
        # embedding_mode: independent | contextualized; contextualized embeds each chunk with
        # its whole document — local:<hf-id> models use late chunking (extra 'late'), other
        # models must be a contextualized LiteLLM model e.g. voyage/voyage-context-4; not with
        # retrieval_mode bm25.
        "embedding_mode": "independent",
    }
