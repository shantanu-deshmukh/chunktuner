"""Domain models — single source of truth for library, CLI, and API."""

from typing import Any, Literal, Protocol, Self, get_args, runtime_checkable

from pydantic import BaseModel, Field, model_validator

ContentType = Literal["text", "markdown", "html", "pdf", "docx", "pptx", "code"]
UseCase = Literal["rag_qa", "search", "summarization", "code_assist"]
# Valid ``UseCase`` values, for validating plain-string inputs (CLI flags, MCP, HTTP).
USE_CASES: tuple[str, ...] = get_args(UseCase)
# ``trivial``: placeholder dataset from ``trivial_dataset_for_docs`` (no real questions);
# scores computed on it are smoke-test quality only.
DatasetSource = Literal["llm_generated", "user_provided", "trivial"]
# ``document``: each query ranks only chunks of its own document (default).
# ``corpus``: each query ranks every chunk in the corpus (distractors from other docs compete).
RetrievalScope = Literal["document", "corpus"]
# First-stage retrieval: ``dense`` (embedding cosine, default), ``bm25`` (lexical, no
# embedding calls), or ``hybrid`` (dense and BM25 rankings fused with reciprocal rank fusion).
RetrievalMode = Literal["dense", "bm25", "hybrid"]
# How chunk vectors are computed: ``independent`` (each chunk embedded on its own, default) or
# ``contextualized`` (each chunk vector also sees its whole document: local late chunking or a
# hosted contextualized-embedding API). Applies to dense and hybrid retrieval, not bm25.
EmbeddingMode = Literal["independent", "contextualized"]


class Document(BaseModel):
    """Ingested unit of text (file, URL, or synthetic) passed to chunking and evaluation."""

    id: str
    content: str
    content_type: ContentType
    path: str | None = None
    source_url: str | None = None
    metadata: dict = Field(default_factory=dict)
    group_id: str | None = None
    page_number: int | None = None
    language: str | None = None


class Chunk(BaseModel):
    """Text span within a `Document`; offsets must satisfy ``doc.content[start:end] == text``."""

    id: str
    document_id: str
    text: str
    start_offset: int
    end_offset: int
    tokens: int | None = None
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_offsets(self) -> Self:
        if self.start_offset < 0:
            raise ValueError(f"start_offset must be >= 0, got {self.start_offset}")
        if self.end_offset <= self.start_offset:
            raise ValueError(
                f"end_offset ({self.end_offset}) must be > start_offset ({self.start_offset})"
            )
        return self

    @classmethod
    def from_document(
        cls,
        doc: Document,
        *,
        id: str,
        start_offset: int,
        end_offset: int,
        **kwargs: Any,
    ) -> Self:
        """Build a chunk from ``doc`` slices; ``text`` is always ``doc.content[start:end]``."""
        n = len(doc.content)
        if not (0 <= start_offset < end_offset <= n):
            raise ValueError(
                f"Offsets [{start_offset}:{end_offset}] out of bounds for doc {doc.id!r} "
                f"(length {n})"
            )
        text = doc.content[start_offset:end_offset]
        return cls(
            id=id,
            document_id=doc.id,
            text=text,
            start_offset=start_offset,
            end_offset=end_offset,
            **kwargs,
        )


class ChunkConfig(BaseModel):
    """Named strategy plus strategy-specific hyperparameters (``params``)."""

    name: str
    params: dict = Field(default_factory=dict)


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Pluggable chunker: exposes metadata, ``chunk()``, parameter schema, and search grid."""

    name: str
    supported_content_types: list[str]
    description: str

    def chunk(self, doc: Document, config: ChunkConfig) -> list[Chunk]: ...

    def param_schema(self) -> dict: ...

    def default_param_grid(self) -> list[dict]: ...


class EvalQuery(BaseModel):
    id: str
    question: str
    document_id: str
    answer_spans: list[tuple[int, int]]
    reference_answer: str | None = None


class EvalDataset(BaseModel):
    name: str
    queries: list[EvalQuery]
    source: DatasetSource = "llm_generated"


class EvalMetrics(BaseModel):
    """Retrieval and optional generation metrics aggregated for one strategy run."""

    token_iou: float = 0.0
    token_precision: float = 0.0
    token_recall: float = 0.0
    recall_at_k: dict[int, float] = Field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = Field(default_factory=dict)
    avg_tokens_per_query: float = 0.0
    duplication_ratio: float = 0.0
    avg_chunk_length: float = 0.0
    chunk_length_std: float = 0.0
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    # Corpus-scope ranking metrics (query ranked against ALL chunks; only chunks of the
    # query's own document can be relevant). ``None`` on results produced before they existed.
    corpus_recall_at_k: dict[int, float] | None = None
    corpus_mrr: float | None = None
    corpus_ndcg_at_k: dict[int, float] | None = None
    embedding_latency_ms: float = 0.0
    total_embedding_tokens: int = 0
    # Retrieval pipeline used for the ranking metrics. ``None`` on results produced before
    # these fields existed. ``reranker`` is the reranker's ``profile_name``;
    # ``reranker_overflow_ratio`` is the fraction of chunks longer (in evaluator tokens) than
    # the reranker's input window (``None`` without a reranker or when the window is unknown).
    retrieval_mode: str | None = None
    reranker: str | None = None
    reranker_overflow_ratio: float | None = None
    # Embedding mode used for dense vectors (dense and hybrid retrieval); ``None`` for bm25
    # and on results produced before this field existed.
    embedding_mode: str | None = None


class EvalResult(BaseModel):
    """Outcome of evaluating one ``(strategy, ChunkConfig)`` on a corpus and dataset."""

    strategy_name: str
    config: ChunkConfig
    embedding_profile: str
    metrics: EvalMetrics
    score: float


class Recommendation(BaseModel):
    """Ranked evaluation results from tuning, including the best config and optional baseline."""

    content_type: str
    use_case: UseCase
    embedding_profile: str
    best: EvalResult
    ranked: list[EvalResult]
    baseline: EvalResult | None = None


class CostEstimate(BaseModel):
    total_tokens: int
    embedding_cost_usd: float
    llm_cost_usd: float
    estimated_wall_time_min: float
    strategy_configs: int
    # Set only when an LLM-generated eval dataset is estimated explicitly (``llm_model`` given).
    llm_model: str | None = None
    llm_dataset_tokens: int | None = None
    # Set only when generation metrics are estimated (answer generation + RAGAS judge calls).
    generation_model: str | None = None
    generation_llm_calls: int | None = None
    generation_tokens: int | None = None
    generation_cost_usd: float | None = None


class EmbeddingFunction(Protocol):
    """Embeds chunk texts and queries; ``profile_name`` labels the model or dummy profile."""

    profile_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class ContextualizedEmbeddingFunction(Protocol):
    """Embeds chunks in the context of their whole document, and queries.

    ``embed_chunk_groups`` takes ``(document text, [(start, end), ...])`` groups and returns,
    per group, one vector per span in input order. Spans are char offsets into the document
    text and may overlap. ``profile_name`` labels the model or dummy profile.
    """

    profile_name: str

    def embed_chunk_groups(
        self, groups: list[tuple[str, list[tuple[int, int]]]]
    ) -> list[list[list[float]]]: ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    """Second-stage scorer: one relevance score per document for ``query``, in input order.

    ``profile_name`` labels the model; ``max_input_tokens`` is its input window (``None`` when
    unknown or not applicable).
    """

    profile_name: str
    max_input_tokens: int | None

    def score(self, query: str, documents: list[str]) -> list[float]: ...
