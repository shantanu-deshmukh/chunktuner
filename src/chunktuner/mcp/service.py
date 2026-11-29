"""MCP / HTTP shared logic (path validation for corpus ``path`` arguments)."""

import json
import logging
import os
from pathlib import Path
from typing import Any, cast

from chunktuner.api.security import _resolved_base_dir, require_under_base
from chunktuner.cache.wrapped_embeddings import maybe_cache_embeddings
from chunktuner.chunking.bootstrap import build_full_registry
from chunktuner.chunking.registry import StrategyRegistry
from chunktuner.cli.common import baseline_unsupported, filter_supported_docs
from chunktuner.config import (
    DEFAULT_LLM_MODEL,
    WorkspaceConfig,
    resolve_provider_config,
    workspace_cache_dir,
)
from chunktuner.eval.cost_estimator import CostEstimator
from chunktuner.eval.dataset_sources import (
    load_or_generate_dataset,
    load_user_dataset,
    trivial_dataset_warning,
)
from chunktuner.eval.embeddings import (
    embedding_from_spec,
    is_local_embedding_spec,
    validate_embedding_model_spec,
)
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.ragas_bridge import ragas_installed
from chunktuner.eval.rerankers import reranker_from_spec, validate_reranker_spec
from chunktuner.eval.score_calculator import ScoreCalculator
from chunktuner.eval.trivial_dataset import is_trivial, trivial_dataset_for_docs
from chunktuner.ingestion.file_ingestor import FileIngestor
from chunktuner.ingestion.repo_ingestor import RepoIngestor
from chunktuner.ingestion.url_ingestor import URLIngestor, is_url
from chunktuner.models import (
    USE_CASES,
    ChunkConfig,
    Document,
    EmbeddingFunction,
    EmbeddingMode,
    EvalDataset,
    Reranker,
    RetrievalMode,
    RetrievalScope,
    UseCase,
)
from chunktuner.tuner.auto_tuner import AutoTuner, ProgressFn

DEFAULT_MAX_PREVIEW_CHARS = 500_000
ALLOW_URLS_ENV = "CHUNK_TUNER_ALLOW_URLS"
URL_INPUTS_DISABLED = "URL inputs are disabled; set CHUNK_TUNER_ALLOW_URLS=1 to allow http(s) URLs"
REPO_NEEDS_LOCAL_DIR = "repo takes a local directory under CHUNK_TUNER_BASE_DIR"

log = logging.getLogger("chunktuner.mcp.service")

_ws_defaults = WorkspaceConfig()
_MCP_API_BASE, _MCP_API_KEY = resolve_provider_config(_ws_defaults)
_MCP_LLM_MODEL = os.environ.get("CHUNKTUNER_LLM_MODEL") or DEFAULT_LLM_MODEL


def _mcp_registry() -> StrategyRegistry:
    """Full registry whose ``agentic`` strategy uses the MCP LLM model and provider config."""
    return build_full_registry(
        llm_model=_MCP_LLM_MODEL, llm_api_base=_MCP_API_BASE, llm_api_key=_MCP_API_KEY
    )


def max_preview_chars() -> int:
    raw = os.environ.get("CHUNKTUNER_MAX_PREVIEW_CHARS")
    if raw is None or not str(raw).strip():
        return DEFAULT_MAX_PREVIEW_CHARS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_PREVIEW_CHARS


def url_inputs_allowed() -> bool:
    """True iff ``CHUNK_TUNER_ALLOW_URLS`` is exactly ``"1"`` (read on every call)."""
    return os.environ.get(ALLOW_URLS_ENV) == "1"


def _require_url_allowed() -> None:
    """Refuse URL inputs (before any network access) unless the env gate is on."""
    if not url_inputs_allowed():
        raise ValueError(URL_INPUTS_DISABLED)


def _fetch_url(url: str) -> Document:
    """Fetch one URL through the SSRF guard; every failure becomes a ``ValueError``."""
    _require_url_allowed()
    try:
        doc = URLIngestor().ingest_url(url)
    except ImportError as exc:
        raise ValueError(str(exc)) from exc
    except ValueError as exc:  # URLGuardError (SSRF refusal, size/redirect/HTTP failure)
        raise ValueError(str(exc)) from exc
    log.info("url_fetch doc_id=%s chars=%d", doc.id, len(doc.content))
    return doc


def _resolve_source(path: str, repo: bool) -> Path | str:
    """Validate a corpus ``path``: an http(s) URL (gated) or a local path under the base dir.

    Returns the URL string (not fetched yet) or the resolved local ``Path``.
    """
    if is_url(path):
        if repo:
            raise ValueError(REPO_NEEDS_LOCAL_DIR)
        _require_url_allowed()
        return path
    p = require_under_base(path)
    if not p.exists():
        raise ValueError("path does not exist")
    if repo and not p.is_dir():
        raise ValueError(REPO_NEEDS_LOCAL_DIR)
    return p


def _load_docs(src: Path | str, repo: bool) -> tuple[list[Document], Path]:
    """Load documents for a resolved source; the ``Path`` is the dataset-resolution root."""
    if isinstance(src, str):
        return [_fetch_url(src)], _resolved_base_dir()
    if repo:
        base = _resolved_base_dir()
        docs = []
        for d in RepoIngestor().ingest_repo(src):
            try:
                Path(d.path or "").resolve().relative_to(base)
            except ValueError:
                continue
            docs.append(d)
        return docs, src
    root = src.parent if src.is_file() else src
    fi = FileIngestor(root=root)
    return (fi.ingest_path(src) if src.is_file() else fi.ingest_dir(src)), root


def _validate_strategies(names: list[str]) -> None:
    reg = build_full_registry()
    available = set(reg.names())
    invalid = [n for n in names if n not in available]
    if invalid:
        raise ValueError(f"Unknown strategy name(s): {invalid}. Available: {sorted(available)}")


def list_strategies_impl(content_type: str | None = None) -> list[dict]:
    reg = build_full_registry()
    out: list[dict] = []
    for s in reg.list(content_type):
        out.append(
            {
                "name": s.name,
                "description": s.description,
                "supported_content_types": s.supported_content_types,
                "supported_params": s.param_schema(),
            }
        )
    return out


def mcp_cache_dir() -> Path:
    """Embedding + generated-dataset cache dir (workspace default, as ``chunk-tune cache``)."""
    return workspace_cache_dir(_ws_defaults)


def _check_use_case(use_case: str) -> None:
    if use_case not in USE_CASES:
        raise ValueError(f"Unknown use_case {use_case!r}. Valid choices: {list(USE_CASES)}")


def _check_retrieval_scope(retrieval_scope: str) -> None:
    if retrieval_scope not in ("document", "corpus"):
        raise ValueError(f"retrieval_scope must be 'document' or 'corpus', got {retrieval_scope!r}")


def _check_retrieval_mode(retrieval_mode: str) -> None:
    """Validate ``retrieval_mode``; ``bm25``/``hybrid`` also need the optional ``bm25`` extra."""
    if retrieval_mode not in ("dense", "bm25", "hybrid"):
        raise ValueError(
            f"retrieval_mode must be 'dense', 'bm25' or 'hybrid', got {retrieval_mode!r}"
        )
    if retrieval_mode != "dense":
        try:
            import bm25s  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                f"retrieval_mode={retrieval_mode!r} needs the optional 'bm25' extra: "
                "uv add 'chunktuner[bm25]' or pip install 'chunktuner[bm25]'"
            ) from exc


def _check_embedding_mode(embedding_mode: str, retrieval_mode: str) -> None:
    """Validate ``embedding_mode`` and its conflict with ``retrieval_mode='bm25'``."""
    if embedding_mode not in ("independent", "contextualized"):
        raise ValueError(
            f"embedding_mode must be 'independent' or 'contextualized', got {embedding_mode!r}"
        )
    if embedding_mode == "contextualized" and retrieval_mode == "bm25":
        raise ValueError(
            "embedding_mode 'contextualized' cannot be used with retrieval_mode 'bm25' "
            "(BM25 does not embed chunks); use retrieval_mode 'dense' or 'hybrid'"
        )


def _check_generation_metrics(generation_metrics: bool) -> None:
    """Generation metrics need the optional ``ragas`` extra (error instead of a silent skip)."""
    if generation_metrics and not ragas_installed():
        raise ValueError(
            "generation_metrics=true needs the optional 'ragas' extra: "
            "uv add 'chunktuner[ragas]' or pip install 'chunktuner[ragas]'"
        )


_GENERATION_SKIPPED_WARNING = (
    "generation_metrics skipped: the trivial placeholder dataset has no real questions; "
    "pass dataset_path or generate_dataset=true to compute faithfulness / answer_relevancy."
)


def _generation_warnings(generation_metrics: bool, ds: EvalDataset) -> list[str]:
    """Surface the evaluator's trivial-dataset skip of generation metrics in ``warnings``."""
    return [_GENERATION_SKIPPED_WARNING] if generation_metrics and is_trivial(ds) else []


def _check_embedding_model(embedding_model: str | None) -> None:
    """Validate an embedding model spec without building it (``None`` = dummy embeddings)."""
    if embedding_model is not None:
        validate_embedding_model_spec(embedding_model)


def _check_reranker(reranker: str | None) -> str | None:
    """Validate a reranker spec string without building it (``None`` = no reranker)."""
    if reranker is None:
        return None
    return validate_reranker_spec(reranker)


def _build_reranker(reranker: str | None) -> Reranker | None:
    """Build the reranker; a missing optional extra becomes a ``ValueError`` (tool error)."""
    try:
        return reranker_from_spec(reranker)
    except ImportError as exc:
        raise ValueError(str(exc)) from exc


def _check_dataset_args(dataset_path: str | None, generate_dataset: bool) -> Path | None:
    """Validate dataset args up front; ``dataset_path`` must be under CHUNK_TUNER_BASE_DIR."""
    if dataset_path is not None and generate_dataset:
        raise ValueError("dataset_path and generate_dataset are mutually exclusive")
    if dataset_path is None:
        return None
    dp = require_under_base(dataset_path)
    if not dp.is_file():
        raise ValueError("dataset_path does not exist or is not a file")
    return dp


def _embedding_fn(
    embedding_model: str | None,
    use_cache: bool,
    embedding_mode: str = "independent",
) -> EmbeddingFunction:
    """Build (and optionally cache) the embedding backend; errors become ``ValueError``."""
    try:
        embed = embedding_from_spec(
            embedding_model,
            cast(EmbeddingMode, embedding_mode),
            api_base=_MCP_API_BASE,
            api_key=_MCP_API_KEY,
        )
    except ImportError as exc:
        raise ValueError(str(exc)) from exc
    return maybe_cache_embeddings(embed, mcp_cache_dir(), enabled=use_cache)


def _mcp_strategies_hint(names: list[str]) -> str:
    return f"strategies={json.dumps(names)}"


def _supported_docs(
    docs: list[Document], names: list[str], reg: StrategyRegistry
) -> tuple[list[Document], list[str]]:
    """Keep docs every strategy in ``names`` supports; skip messages go to ``warnings``."""
    kept, messages = filter_supported_docs(docs, names, reg, hint=_mcp_strategies_hint)
    if not kept:
        detail = " ".join(messages)
        raise ValueError(
            f"No documents under path are supported by {', '.join(names)}. {detail}".strip()
        )
    return kept, messages


def _ingest(
    src: Path | str,
    max_docs: int,
    content_type: str | None = None,
    *,
    names: list[str] | None = None,
    reg: StrategyRegistry | None = None,
    repo: bool = False,
) -> tuple[list[Document], Path, list[str]]:
    """Ingest ``src`` (local path, URL or repo dir); with ``content_type``, keep matching docs.

    With ``names``/``reg``, also drop docs some strategy in ``names`` cannot chunk (before
    the ``max_docs`` cap); the third item holds the skip messages.
    """
    docs, root = _load_docs(src, repo)
    if content_type is not None:
        found = sorted({d.content_type for d in docs})
        docs = [d for d in docs if d.content_type == content_type]
        if not docs:
            raise ValueError(
                f"No documents with content_type={content_type!r} under path (found: {found})"
            )
    skipped: list[str] = []
    if names and reg is not None:
        docs, skipped = _supported_docs(docs, names, reg)
    return docs[:max_docs], root, skipped


def _resolve_dataset(
    docs: list[Document],
    root: Path,
    dataset_file: Path | None,
    generate_dataset: bool,
) -> tuple[EvalDataset, list[str]]:
    if dataset_file is not None:
        return load_user_dataset(dataset_file, docs, root)
    if generate_dataset:
        ds, _path, _hit = load_or_generate_dataset(
            docs,
            llm_model=_MCP_LLM_MODEL,
            cache_dir=mcp_cache_dir(),
            llm_api_base=_MCP_API_BASE,
            llm_api_key=_MCP_API_KEY,
        )
        warnings = []
        if len(ds.queries) < 20:
            warnings.append(
                f"Only {len(ds.queries)} eval queries (20+ recommended); metrics will be noisy."
            )
        return ds, warnings
    return trivial_dataset_for_docs(docs), [
        trivial_dataset_warning("dataset_path", "generate_dataset=true")
    ]


def _dry_run_generation_queries(
    generation_metrics: bool,
    docs: list[Document],
    root: Path,
    dataset_file: Path | None,
    generate_dataset: bool,
) -> tuple[int | None, list[str]]:
    """Query count for the generation-metrics estimate, plus warnings (no API calls).

    ``dataset_path``: its query count; ``generate_dataset``: ``None`` (the estimator's default
    generation budget); trivial dataset: 0, since the evaluator skips generation metrics.
    """
    if not generation_metrics:
        return None, []
    if dataset_file is not None:
        ds, _warnings = load_user_dataset(dataset_file, docs, root)
        return len(ds.queries), []
    if generate_dataset:
        return None, []
    return 0, [_GENERATION_SKIPPED_WARNING]


def preview_chunks_impl(
    text: str | None,
    strategy_name: str,
    config: dict[str, Any],
    content_type: str = "markdown",
    *,
    url: str | None = None,
) -> list[dict]:
    """Chunk inline ``text`` or one fetched ``url`` (exactly one; URLs need the env gate).

    For ``url`` the fetched document's detected content type is used, not ``content_type``.
    """
    if (text is None) == (url is None):
        raise ValueError("preview_chunks needs exactly one of text or url")
    if url is not None:
        if not is_url(url):
            raise ValueError("url must be an http(s) URL")
        _require_url_allowed()
    lim = max_preview_chars()
    if text is not None and len(text) > lim:
        raise ValueError(
            f"preview_chunks text length {len(text)} exceeds limit of {lim} chars. "
            "Trim your input or use evaluate_chunking with a file path."
        )
    reg = _mcp_registry()
    strat = reg.get(strategy_name)
    if url is not None:
        fetched = _fetch_url(url)
        if len(fetched.content) > lim:
            raise ValueError(
                f"preview_chunks fetched content length {len(fetched.content)} exceeds limit "
                f"of {lim} chars. Use evaluate_chunking with the URL as path."
            )
        doc = Document(id="preview", content=fetched.content, content_type=fetched.content_type)
    else:
        doc = Document(id="preview", content=cast(str, text), content_type=cast(Any, content_type))
    cfg = ChunkConfig(name=strategy_name, params=config)
    chunks = strat.chunk(doc, cfg)
    return [
        {
            "id": c.id,
            "text": c.text,
            "start_offset": c.start_offset,
            "end_offset": c.end_offset,
            "tokens": c.tokens,
        }
        for c in chunks
    ]


def evaluate_chunking_impl(
    path: str,
    use_case: str,
    *,
    content_type: str | None = None,
    strategies: list[str] | None = None,
    max_docs: int = 20,
    top_k: int = 5,
    dry_run: bool = False,
    embedding_model: str | None = None,
    dataset_path: str | None = None,
    generate_dataset: bool = False,
    retrieval_scope: str = "document",
    retrieval_mode: str = "dense",
    reranker: str | None = None,
    embedding_mode: str = "independent",
    use_cache: bool = True,
    generation_metrics: bool = False,
    repo: bool = False,
    progress: ProgressFn | None = None,
) -> dict:
    """Evaluate strategies' default grids (or estimate cost with ``dry_run``).

    ``content_type`` keeps only documents of that type and the strategies supporting it
    (`recommend_config` uses it the same way to select strategies). ``top_k`` does not
    affect metrics (effective k = 2000-token budget / avg chunk tokens). With
    ``generate_dataset`` there is no confirmation prompt: call with ``dry_run=True`` first
    to see the LLM cost. ``generation_metrics`` (RAGAS faithfulness / answer relevancy,
    report-only) likewise has no prompt; the dry run reports its ``generation_*`` cost.
    ``path`` may be an http(s) URL when ``CHUNK_TUNER_ALLOW_URLS=1`` (one fetched document);
    ``repo`` walks a local directory with `RepoIngestor` (skips vendor dirs).
    ``progress(done, total, message)`` is called after each evaluated config (not in dry runs).
    """
    src = _resolve_source(path, repo)
    _check_use_case(use_case)
    dataset_file = _check_dataset_args(dataset_path, generate_dataset)
    _check_retrieval_scope(retrieval_scope)
    _check_retrieval_mode(retrieval_mode)
    _check_embedding_mode(embedding_mode, retrieval_mode)
    _check_embedding_model(embedding_model)
    reranker_spec = _check_reranker(reranker)
    _check_generation_metrics(generation_metrics)
    if strategies is not None:
        _validate_strategies(strategies)
    reg = _mcp_registry()
    names = strategies or ["fixed_tokens", "recursive_character"]
    if content_type is not None:
        allowed = set(reg.names(content_type))
        names = [n for n in names if n in allowed]
        if not names:
            raise ValueError(
                f"None of the requested strategies support content_type={content_type!r}. "
                f"Strategies for it: {sorted(allowed)}"
            )
    if dry_run:
        docs, root, skipped = _ingest(src, max_docs, content_type, names=names, reg=reg, repo=repo)
        grid: dict[str, list[dict]] = {n: reg.get(n).default_param_grid() for n in names}
        gen_queries, gen_warnings = _dry_run_generation_queries(
            generation_metrics, docs, root, dataset_file, generate_dataset
        )
        est = CostEstimator().estimate(
            docs,
            names,
            grid,
            embedding_model or "text-embedding-3-small",
            llm_model=_MCP_LLM_MODEL if generate_dataset else None,
            generation_metrics=generation_metrics,
            generation_model=_MCP_LLM_MODEL,
            generation_queries=gen_queries,
        )
        if retrieval_mode == "bm25":
            # BM25 ranks lexically: no chunk or query is embedded (same as the CLI estimate).
            est = est.model_copy(
                update={
                    "total_tokens": 0,
                    "embedding_cost_usd": 0.0,
                    "estimated_wall_time_min": 0.0,
                }
            )
        elif is_local_embedding_spec(embedding_model):
            # Local sentence-transformers models run on this machine: no embedding API cost.
            est = est.model_copy(update={"embedding_cost_usd": 0.0})
        out = est.model_dump(exclude_none=True)
        if skipped or gen_warnings:
            out["warnings"] = skipped + gen_warnings
        return out
    embed = _embedding_fn(embedding_model, use_cache, embedding_mode)
    docs, root, skipped = _ingest(src, max_docs, content_type, names=names, reg=reg, repo=repo)
    ds, warnings = _resolve_dataset(docs, root, dataset_file, generate_dataset)
    warnings = skipped + warnings + _generation_warnings(generation_metrics, ds)
    scope = cast(RetrievalScope, retrieval_scope)
    ev = Evaluator(
        embed,
        top_k=top_k,
        enable_generation_metrics=generation_metrics,
        llm_answer_model=_MCP_LLM_MODEL,
        llm_api_base=_MCP_API_BASE,
        llm_api_key=_MCP_API_KEY,
        retrieval_scope=scope,
        retrieval_mode=cast(RetrievalMode, retrieval_mode),
        reranker=_build_reranker(reranker_spec),
        embedding_mode=cast(EmbeddingMode, embedding_mode),
    )
    scorer = ScoreCalculator(cast(UseCase, use_case), retrieval_scope=scope)
    jobs = [(n, dict(p)) for n in names for p in reg.get(n).default_param_grid()]
    results = []
    for i, (n, params) in enumerate(jobs, start=1):
        cfg = ChunkConfig(name=n, params=params)
        results.append(ev.evaluate(reg.get(n), cfg, docs, ds, scorer=scorer))
        if progress is not None:
            try:
                progress(i, len(jobs), f"{n} {params}")
            except Exception as exc:  # a broken callback must not abort the evaluation
                log.warning("progress callback failed: %s", exc)
    return {
        "dataset_summary": {"queries": len(ds.queries), "source": ds.source},
        "results": [r.model_dump() for r in results],
        "warnings": warnings,
    }


def recommend_config_impl(
    path: str,
    use_case: str,
    *,
    content_type: str | None = None,
    strategies: list[str] | None = None,
    max_docs: int = 20,
    top_k: int = 5,
    embedding_model: str | None = None,
    dataset_path: str | None = None,
    generate_dataset: bool = False,
    retrieval_scope: str = "document",
    retrieval_mode: str = "dense",
    reranker: str | None = None,
    embedding_mode: str = "independent",
    use_cache: bool = True,
    generation_metrics: bool = False,
    repo: bool = False,
    progress: ProgressFn | None = None,
) -> dict:
    """Run the tuner; ``generate_dataset`` has no prompt — estimate via evaluate dry_run first.

    ``path``/``repo`` behave as in `evaluate_chunking_impl` (gated URLs, repo directories).
    ``progress(done, total, message)`` is passed to `AutoTuner.recommend` (once per config).
    """
    src = _resolve_source(path, repo)
    _check_use_case(use_case)
    dataset_file = _check_dataset_args(dataset_path, generate_dataset)
    _check_retrieval_scope(retrieval_scope)
    _check_retrieval_mode(retrieval_mode)
    _check_embedding_mode(embedding_mode, retrieval_mode)
    _check_embedding_model(embedding_model)
    reranker_spec = _check_reranker(reranker)
    _check_generation_metrics(generation_metrics)
    if strategies is not None:
        _validate_strategies(strategies)
    embed = _embedding_fn(embedding_model, use_cache, embedding_mode)
    reg = _mcp_registry()
    uc = cast(UseCase, use_case)
    scope = cast(RetrievalScope, retrieval_scope)
    tuner = AutoTuner(
        reg,
        Evaluator(
            embed,
            top_k=top_k,
            enable_generation_metrics=generation_metrics,
            llm_answer_model=_MCP_LLM_MODEL,
            llm_api_base=_MCP_API_BASE,
            llm_api_key=_MCP_API_KEY,
            retrieval_scope=scope,
            retrieval_mode=cast(RetrievalMode, retrieval_mode),
            reranker=_build_reranker(reranker_spec),
            embedding_mode=cast(EmbeddingMode, embedding_mode),
        ),
        ScoreCalculator(uc, retrieval_scope=scope),
    )
    strat_names = strategies or ["fixed_tokens", "recursive_character"]
    # Strategies that actually run: with ``content_type`` the tuner keeps only those supporting
    # it, and runs just the baseline when none does.
    run_names = strat_names
    if content_type is not None:
        run_names = [n for n in strat_names if n in set(reg.names(content_type))]
        if not run_names:
            bl_cfg = tuner._baseline_config(content_type)
            run_names = [bl_cfg.name] if bl_cfg is not None else []
    docs, root, skipped = _ingest(src, max_docs, names=run_names, reg=reg, repo=repo)
    if not docs:
        raise ValueError("No documents to tune on")
    ds, warnings = _resolve_dataset(docs, root, dataset_file, generate_dataset)
    warnings = skipped + warnings + _generation_warnings(generation_metrics, ds)
    ct = content_type or docs[0].content_type
    bl_msg = baseline_unsupported(tuner, ct, docs)
    if bl_msg:
        warnings.append(bl_msg)
    rec = tuner.recommend(
        docs,
        uc,
        strategies=strat_names,
        max_docs=max_docs,
        baseline=bl_msg is None,
        content_type=content_type,
        dataset=ds,
        progress=progress,
    )
    out = rec.model_dump()
    out["warnings"] = warnings
    return out
