"""MCP tool registrations on the SDK v2 ``MCPServer`` (stdio-safe logging to stderr only)."""

import logging
import time
from collections.abc import Callable
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar

from pydantic import Field

from chunktuner.mcp.service import (
    evaluate_chunking_impl,
    list_strategies_impl,
    preview_chunks_impl,
    recommend_config_impl,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import Context

log = logging.getLogger("chunktuner.mcp.tools")

T = TypeVar("T")

TopK = Annotated[
    int,
    Field(
        description=(
            "Kept for compatibility; does NOT affect metrics or scores. Retrieval depth is the "
            "effective k = 2000-token context budget / avg chunk tokens."
        )
    ),
]
DatasetPath = Annotated[
    str | None,
    Field(
        description=(
            "Optional JSON/YAML eval dataset file (must be under CHUNK_TUNER_BASE_DIR). "
            "document_id may be the file path relative to `path`, an absolute path, or the "
            "file name. Mutually exclusive with generate_dataset."
        )
    ),
]
GenerateDataset = Annotated[
    bool,
    Field(
        description=(
            "Generate eval questions with the server's LLM (CHUNKTUNER_LLM_MODEL; may be paid). "
            "No confirmation prompt: call evaluate_chunking with dry_run=true and "
            "generate_dataset=true first to see llm_dataset_tokens / llm_cost_usd. The dataset "
            "is cached and reused for identical documents. Default: a trivial placeholder "
            "dataset (see `warnings` in the response)."
        )
    ),
]
RetrievalScopeArg = Annotated[
    Literal["document", "corpus"],
    Field(
        description=(
            "Ranking used for score's rank metrics: 'document' (gold document's chunks only) "
            "or 'corpus' (all chunks of all documents)."
        )
    ),
]
RetrievalModeArg = Annotated[
    Literal["dense", "bm25", "hybrid"],
    Field(
        description=(
            "First-stage retrieval for the rank metrics: 'dense' (embedding similarity), "
            "'bm25' (lexical BM25) or 'hybrid' (dense + BM25 fused with reciprocal rank "
            "fusion). 'bm25' and 'hybrid' need the optional 'bm25' extra."
        )
    ),
]
RerankerArg = Annotated[
    str | None,
    Field(
        description=(
            "Optional second-stage reranker spec: 'dummy' (deterministic lexical overlap, no "
            "cost), 'local' or 'local:<hf-model-id>' (runs a local CrossEncoder and downloads "
            "the model; needs the optional 'late' extra), or any other string as a LiteLLM "
            "rerank model (e.g. 'cohere/rerank-v3.5'; uses the provider's env vars and may "
            "cost money). Default: no reranker."
        )
    ),
]
EmbeddingModeArg = Annotated[
    Literal["independent", "contextualized"],
    Field(
        description=(
            "How dense chunk vectors are computed: 'independent' (each chunk embedded on its "
            "own) or 'contextualized' (each chunk embedded with its whole document). With "
            "'contextualized', 'local:<hf-model-id>' models use late chunking (needs the "
            "optional 'late' extra and downloads the Hugging Face model); any other model must "
            "be a contextualized LiteLLM embedding model (e.g. 'voyage/voyage-context-4'). "
            "Not allowed with retrieval_mode 'bm25'."
        )
    ),
]
GenerationMetrics = Annotated[
    bool,
    Field(
        description=(
            "Also compute RAGAS generation metrics (faithfulness, answer_relevancy): the "
            "server's LLM (CHUNKTUNER_LLM_MODEL; may be paid) answers each eval query from the "
            "retrieved chunks and judges the answers. Report-only: not part of the composite "
            "score. Needs the optional 'ragas' extra. No confirmation prompt: call "
            "evaluate_chunking with dry_run=true and generation_metrics=true first to see "
            "generation_llm_calls / generation_cost_usd. Skipped (with a warning) for the "
            "trivial placeholder dataset; pass dataset_path or generate_dataset=true."
        )
    ),
]
CorpusPath = Annotated[
    str,
    Field(
        description=(
            "Corpus file or directory under CHUNK_TUNER_BASE_DIR, or one http(s) URL when the "
            "server sets CHUNK_TUNER_ALLOW_URLS=1 (fetched once through an SSRF guard: private, "
            "loopback and link-local hosts are refused; HTML/Markdown/text, PDF with the "
            "'docling' extra). URLs are rejected while the env var is unset or not '1'."
        )
    ),
]
RepoArg = Annotated[
    bool,
    Field(
        description=(
            "Treat `path` as a code repository: walk the directory under CHUNK_TUNER_BASE_DIR "
            "for code and Markdown/text files, skipping node_modules, .git, __pycache__, dist, "
            "build, .venv, venv and *.min.js. Not allowed with a URL."
        )
    ),
]
UseCache = Annotated[
    bool,
    Field(description="Use the SQLite embedding cache for real embedding models."),
]
_eval_sem = BoundedSemaphore(5)

# Errors whose message is meant for the caller (bad arguments, paths outside
# CHUNK_TUNER_BASE_DIR, URL gate, no results). SDK v2 masks the text of any other exception.
_CALLER_ERRORS = (ValueError, RuntimeError)


def _log_tool(name: str, start: float, ok: bool) -> None:
    ms = int((time.perf_counter() - start) * 1000)
    log.info("mcp_tool name=%s ok=%s latency_ms=%s", name, ok, ms)


def _run_tool(name: str, fn: Callable[[], T]) -> T:
    """Run a tool body: timing log, and caller errors as ``ToolError`` (``isError`` + message)."""
    from mcp.server.mcpserver.exceptions import ToolError

    t0 = time.perf_counter()
    try:
        out = fn()
    except _CALLER_ERRORS as exc:
        _log_tool(name, t0, False)
        raise ToolError(str(exc)) from exc
    except Exception:
        _log_tool(name, t0, False)
        raise
    _log_tool(name, t0, True)
    return out


async def _run_eval_tool(
    name: str,
    ctx: "Context | None",
    fn: Callable[[Callable[[int, int, str], None] | None], dict[str, Any]],
) -> dict[str, Any]:
    """Run a long evaluation in a worker thread, sending MCP progress notifications.

    ``fn(progress)`` runs under the shared evaluation semaphore. Progress is reported only when
    the client sent a progress token (the SDK makes ``report_progress`` a no-op otherwise).
    """
    import anyio
    import anyio.from_thread
    import anyio.to_thread

    def progress(done: int, total: int, message: str) -> None:
        if ctx is not None:
            anyio.from_thread.run(ctx.report_progress, done, total, message)

    def work() -> dict[str, Any]:
        with _eval_sem:
            return _run_tool(name, lambda: fn(progress))

    return await anyio.to_thread.run_sync(work)


def register_tools(mcp: object) -> None:
    from mcp.server.mcpserver import Context, MCPServer

    if not isinstance(mcp, MCPServer):
        raise TypeError("Expected MCPServer instance")

    @mcp.tool(structured_output=True)
    def list_strategies(content_type: str | None = None) -> list[dict[str, Any]]:
        """List registered chunking strategies, optionally filtered by content type."""
        return _run_tool("list_strategies", lambda: list_strategies_impl(content_type))

    @mcp.tool(structured_output=True)
    def preview_chunks(
        strategy_name: str,
        text: Annotated[
            str | None, Field(description="Inline text to chunk (exactly one of text / url).")
        ] = None,
        config: dict | None = None,
        content_type: Annotated[
            str, Field(description="Content type of `text` (e.g. markdown, text, code).")
        ] = "markdown",
        url: Annotated[
            str | None,
            Field(
                description=(
                    "http(s) URL to fetch and chunk instead of `text` (exactly one of text / "
                    "url). Needs CHUNK_TUNER_ALLOW_URLS=1 on the server; uses the fetched "
                    "document's detected content type; CHUNKTUNER_MAX_PREVIEW_CHARS applies."
                )
            ),
        ] = None,
    ) -> list[dict[str, Any]]:
        """Chunk inline text, or one URL when CHUNK_TUNER_ALLOW_URLS=1, with one strategy."""
        return _run_tool(
            "preview_chunks",
            lambda: preview_chunks_impl(text, strategy_name, config or {}, content_type, url=url),
        )

    @mcp.tool(structured_output=True)
    async def evaluate_chunking(
        path: CorpusPath,
        use_case: str = "rag_qa",
        content_type: str | None = None,
        strategies: list[str] | None = None,
        max_docs: int = 20,
        top_k: TopK = 5,
        dry_run: bool = False,
        embedding_model: str | None = None,
        dataset_path: DatasetPath = None,
        generate_dataset: GenerateDataset = False,
        retrieval_scope: RetrievalScopeArg = "document",
        retrieval_mode: RetrievalModeArg = "dense",
        reranker: RerankerArg = None,
        embedding_mode: EmbeddingModeArg = "independent",
        use_cache: UseCache = True,
        generation_metrics: GenerationMetrics = False,
        repo: RepoArg = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Dry-run cost estimate or full evaluation (``DummyEmbeddingFunction`` if no model).

        ``content_type`` restricts strategies to those supporting it. Documents some selected
        strategy cannot chunk (e.g. code with text strategies) are skipped. The response includes
        a ``warnings`` list (e.g. skipped documents, or the trivial placeholder dataset is used).
        ``path`` may be an http(s) URL when the server sets CHUNK_TUNER_ALLOW_URLS=1; ``repo``
        walks a code repository directory. Sends a progress notification after each evaluated
        config when the request carries a progress token.
        """
        return await _run_eval_tool(
            "evaluate_chunking",
            ctx,
            lambda progress: evaluate_chunking_impl(
                path,
                use_case,
                content_type=content_type,
                strategies=strategies,
                max_docs=max_docs,
                top_k=top_k,
                dry_run=dry_run,
                embedding_model=embedding_model,
                dataset_path=dataset_path,
                generate_dataset=generate_dataset,
                retrieval_scope=retrieval_scope,
                retrieval_mode=retrieval_mode,
                reranker=reranker,
                embedding_mode=embedding_mode,
                use_cache=use_cache,
                generation_metrics=generation_metrics,
                repo=repo,
                progress=progress,
            ),
        )

    @mcp.tool(structured_output=True)
    async def recommend_config(
        path: CorpusPath,
        use_case: str = "rag_qa",
        content_type: str | None = None,
        strategies: list[str] | None = None,
        max_docs: int = 20,
        top_k: TopK = 5,
        embedding_model: str | None = None,
        dataset_path: DatasetPath = None,
        generate_dataset: GenerateDataset = False,
        retrieval_scope: RetrievalScopeArg = "document",
        retrieval_mode: RetrievalModeArg = "dense",
        reranker: RerankerArg = None,
        embedding_mode: EmbeddingModeArg = "independent",
        use_cache: UseCache = True,
        generation_metrics: GenerationMetrics = False,
        repo: RepoArg = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Run tuner and return ranked ``Recommendation`` (uses dummy embeddings by default).

        Documents some selected strategy cannot chunk (e.g. code with text strategies) are
        skipped. The response adds a ``warnings`` list (e.g. skipped documents, or the trivial
        placeholder dataset is used). ``path`` may be an http(s) URL when the server sets
        CHUNK_TUNER_ALLOW_URLS=1; ``repo`` walks a code repository directory. Sends a progress
        notification after each tuner config (baseline included) when the request carries a
        progress token.
        """
        return await _run_eval_tool(
            "recommend_config",
            ctx,
            lambda progress: recommend_config_impl(
                path,
                use_case,
                content_type=content_type,
                strategies=strategies,
                max_docs=max_docs,
                top_k=top_k,
                embedding_model=embedding_model,
                dataset_path=dataset_path,
                generate_dataset=generate_dataset,
                retrieval_scope=retrieval_scope,
                retrieval_mode=retrieval_mode,
                reranker=reranker,
                embedding_mode=embedding_mode,
                use_cache=use_cache,
                generation_metrics=generation_metrics,
                repo=repo,
                progress=progress,
            ),
        )
