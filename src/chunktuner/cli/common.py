"""Shared CLI helpers."""

import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn, cast

import typer
import yaml
from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table

from chunktuner.chunking.registry import StrategyRegistry
from chunktuner.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOKENIZER_ENCODING,
    WorkspaceConfig,
    load_workspace_config,
)
from chunktuner.ingestion.url_ingestor import URLIngestor, is_url
from chunktuner.models import USE_CASES, Document, EmbeddingMode

console = Console()

_VALID_FORMATS = frozenset({"json", "yaml", "table"})


def validate_output_format(fmt: str) -> None:
    if fmt not in _VALID_FORMATS:
        raise typer.BadParameter(
            f"Unknown output format {fmt!r}. Valid choices: {sorted(_VALID_FORMATS)}",
            param_hint="'--output-format'",
        )


def validate_use_case(use_case: str) -> str:
    """Return ``use_case`` if it is a known scoring profile, else raise ``BadParameter``."""
    if use_case not in USE_CASES:
        raise typer.BadParameter(
            f"Unknown use case {use_case!r}. Valid choices: {list(USE_CASES)}",
            param_hint="'--use-case'",
        )
    return use_case


def load_workspace_path(config: Path | None) -> Path | None:
    if config is not None:
        return config
    p = Path.cwd() / ".autochunk.yaml"
    return p if p.is_file() else None


def emit_output(data: Any, fmt: str) -> None:
    validate_output_format(fmt)
    if isinstance(data, BaseModel):
        payload = data.model_dump(mode="json")
    elif isinstance(data, list) and data and isinstance(data[0], BaseModel):
        payload = [x.model_dump(mode="json") for x in data]
    else:
        payload = data

    if fmt == "json":
        console.print(json.dumps(payload, indent=2, default=str))
    elif fmt == "yaml":
        console.print(yaml.safe_dump(payload, sort_keys=False))
    else:
        _emit_table(payload)


def _emit_table(payload: Any) -> None:
    if isinstance(payload, dict) and "best" in payload:
        rec = payload
        console.print("[bold]Best configuration[/bold]")
        console.print_json(json.dumps(rec.get("best"), indent=2))
        return
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        keys = list(payload[0].keys())
        table = Table(show_header=True)
        for k in keys:
            table.add_column(k)
        for row in payload[:50]:
            table.add_row(*[str(row.get(k, "")) for k in keys])
        console.print(table)
        return
    console.print(str(payload))


# ---------------------------------------------------------------------------
# Shared evaluate / compare / recommend options and helpers
# ---------------------------------------------------------------------------

TOP_K_HELP = (
    "Kept for compatibility; does NOT affect metrics or scores. Retrieval depth is the "
    "effective k = 2000-token context budget / avg chunk tokens."
)
DATASET_HELP = (
    "JSON/YAML eval dataset ('queries': question, document_id, answer_spans, "
    "reference_answer). document_id may be the file path relative to PATH, an absolute "
    "path, or the file name. Mutually exclusive with --generate-dataset."
)
GENERATE_DATASET_HELP = (
    "Generate eval questions with the configured LLM (--llm-model / llm_model; paid unless "
    "local). Run `chunk-tune estimate --generate-dataset` first. Prompts unless --yes; the "
    "result is cached under cache_dir and reused on re-runs."
)
GENERATION_METRICS_HELP = (
    "Also compute RAGAS faithfulness and answer_relevancy (report-only, not in the score; "
    "default: generation_metrics in .autochunk.yaml, else off). Needs the 'ragas' extra, a "
    "real dataset (--dataset / --generate-dataset) and calls the configured LLM "
    "(--llm-model / llm_model; paid unless local) for answers and judging; answer_relevancy "
    "also needs a real --embedding-model. Run `chunk-tune estimate --generation-metrics` "
    "first. Prompts unless --yes."
)
RETRIEVAL_SCOPE_HELP = (
    "Which ranking feeds score's rank metrics (mrr / recall@1): 'document' ranks only the "
    "gold document's chunks; 'corpus' ranks all chunks of all documents."
)
NO_CACHE_HELP = (
    "Disable the SQLite embedding cache under cache_dir (dummy embeddings are never cached)."
)


_RETRIEVAL_SCOPES = ("document", "corpus")


def _validate_retrieval_scope(value: str) -> str:
    if value not in _RETRIEVAL_SCOPES:
        raise typer.BadParameter(f"must be one of: {', '.join(_RETRIEVAL_SCOPES)}")
    return value


def retrieval_scope_option() -> Any:
    # A callback is used instead of `click_type=` so this works on every typer version
    # allowed by pyproject (typer 0.29 removed the `click_type` keyword).
    return typer.Option(
        "document",
        "--retrieval-scope",
        callback=_validate_retrieval_scope,
        help=f"{RETRIEVAL_SCOPE_HELP} [document|corpus]",
    )


RETRIEVAL_MODE_HELP = (
    "First-stage retrieval (default: retrieval_mode in .autochunk.yaml, else dense): 'dense' "
    "ranks by embeddings; 'bm25' ranks lexically and makes no embedding calls; 'hybrid' fuses "
    "both. bm25 and hybrid need the 'bm25' extra."
)
RERANKER_HELP = (
    "Optional second-stage reranker (default: reranker in .autochunk.yaml, else none): "
    "'dummy' (free, lexical, for tests); 'local' or 'local:<hf-model-id>' (cross-encoder, "
    "needs the 'late' extra, downloads a Hugging Face model); anything else is a LiteLLM "
    "rerank model string, e.g. cohere/rerank-english-v3.0 (calls a paid API; its key comes "
    "from the provider's env vars, not --api-base / --api-key)."
)

_RETRIEVAL_MODES = ("dense", "bm25", "hybrid")
DEFAULT_RETRIEVAL_MODE = "dense"


def _validate_retrieval_mode(value: str | None) -> str | None:
    if value is not None and value not in _RETRIEVAL_MODES:
        raise typer.BadParameter(f"must be one of: {', '.join(_RETRIEVAL_MODES)}")
    return value


def retrieval_mode_option() -> Any:
    return typer.Option(
        None,
        "--retrieval-mode",
        callback=_validate_retrieval_mode,
        help=f"{RETRIEVAL_MODE_HELP} [dense|bm25|hybrid]",
    )


def _validate_reranker(value: str | None) -> str | None:
    if value is None:
        return None
    from chunktuner.eval.rerankers import validate_reranker_spec

    try:
        return validate_reranker_spec(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def reranker_option() -> Any:
    return typer.Option(None, "--reranker", callback=_validate_reranker, help=RERANKER_HELP)


def is_paid_reranker_spec(spec: str | None) -> bool:
    """True for a LiteLLM rerank spec (not ``dummy`` / ``local`` / ``local:<id>``)."""
    return (
        spec is not None and spec != "dummy" and spec != "local" and not spec.startswith("local:")
    )


def resolve_retrieval(
    ws: WorkspaceConfig, retrieval_mode: str | None, reranker: str | None
) -> tuple[str, str | None]:
    """``(retrieval_mode, reranker spec)``: flag > yaml key > dense / no reranker."""
    mode = ws_setting(ws, "retrieval_mode", retrieval_mode, DEFAULT_RETRIEVAL_MODE)
    spec = ws_setting(ws, "reranker", reranker, None)
    return mode, spec


def build_retrieval(mode: str, spec: str | None, *, yes: bool) -> Any:
    """Check the bm25 extra for ``mode`` and build the reranker for ``spec``.

    Exits 1 with the install hint when an optional extra is missing. A LiteLLM rerank spec
    asks for confirmation unless ``yes``; it gets no api_base / api_key (the embedding
    provider's may belong to another provider), so LiteLLM reads the provider env vars.
    """
    from chunktuner.eval.lexical import Bm25Index
    from chunktuner.eval.rerankers import reranker_from_spec

    try:
        if mode != "dense":
            Bm25Index([])
        if is_paid_reranker_spec(spec) and not yes:
            typer.confirm(
                f"Reranker {spec!r} calls an external rerank API (paid). Continue?",
                default=False,
                abort=True,
            )
        return reranker_from_spec(spec)
    except ImportError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None


EMBEDDING_MODE_HELP = (
    "How chunks are embedded (default: embedding_mode in .autochunk.yaml, else independent): "
    "'independent' embeds each chunk alone; 'contextualized' embeds each chunk with its whole "
    "document (local:<hf-id> models use late chunking and need the 'late' extra; other models "
    "must be a contextualized LiteLLM model, e.g. voyage/voyage-context-4). Not with "
    "--retrieval-mode bm25."
)

_EMBEDDING_MODES = ("independent", "contextualized")
DEFAULT_EMBEDDING_MODE = "independent"


def _validate_embedding_mode(value: str | None) -> str | None:
    if value is not None and value not in _EMBEDDING_MODES:
        raise typer.BadParameter(f"must be one of: {', '.join(_EMBEDDING_MODES)}")
    return value


def embedding_mode_option() -> Any:
    return typer.Option(
        None,
        "--embedding-mode",
        callback=_validate_embedding_mode,
        help=f"{EMBEDDING_MODE_HELP} [independent|contextualized]",
    )


def resolve_embedding_mode(
    ws: WorkspaceConfig, embedding_mode: str | None, retrieval_mode: str
) -> str:
    """Embedding mode: flag > yaml key > independent. Exits 2 for contextualized + bm25.

    ``retrieval_mode`` is the already resolved one (flag or yaml), so a conflict between a
    yaml key and a flag is caught too.
    """
    mode = ws_setting(ws, "embedding_mode", embedding_mode, DEFAULT_EMBEDDING_MODE)
    if mode == "contextualized" and retrieval_mode == "bm25":
        typer.secho(
            "Error: --embedding-mode contextualized cannot be used with --retrieval-mode bm25 "
            "(bm25 makes no embedding calls); use dense or hybrid.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)
    return mode


def resolve_embedding_model(ws: WorkspaceConfig, embedding_model: str | None) -> str | None:
    """``--embedding-model`` > yaml ``embedding_model``; exits 2 on an invalid spec."""
    from chunktuner.eval.embeddings import validate_embedding_model_spec

    model = embedding_model if embedding_model is not None else ws.embedding_model
    if not model:
        return model
    try:
        validate_embedding_model_spec(model)
    except ValueError as exc:
        typer.secho(f"Error: --embedding-model: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from None
    return model


def build_embedding(
    model: str | None,
    mode: str,
    *,
    api_base: str | None,
    api_key: str | None,
    cache_dir: Path,
    no_cache: bool,
    yes: bool,
) -> Any:
    """Build the (cached) embedding function for ``model`` and ``mode``.

    A non-local model asks for confirmation unless ``yes`` (``local:<id>`` runs locally, no
    API cost). Exits 1 when the 'late' extra is missing and 2 on an invalid spec.
    """
    from chunktuner.cache.wrapped_embeddings import maybe_cache_embeddings
    from chunktuner.eval.embeddings import embedding_from_spec, is_local_embedding_spec

    if model and not is_local_embedding_spec(model) and not yes:
        typer.confirm(
            "Embedding model set — this will call external APIs. Continue?",
            default=False,
            abort=True,
        )
    try:
        fn = embedding_from_spec(
            model, cast(EmbeddingMode, mode), api_base=api_base, api_key=api_key
        )
    except ImportError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from None
    return maybe_cache_embeddings(fn, cache_dir, enabled=not no_cache)


def warn_reranker_overflow(results: list[Any], reranker: Any) -> None:
    """Warn once if any result has chunks longer than the reranker's input window."""
    ratios = [
        r.metrics.reranker_overflow_ratio
        for r in results
        if r is not None and r.metrics.reranker_overflow_ratio
    ]
    if not ratios or reranker is None:
        return
    worst = max(ratios)
    scope = "of chunks" if len(results) == 1 else "of chunks (worst config)"
    warn(
        f"{worst:.0%} {scope} exceed the reranker's input window "
        f"({reranker.max_input_tokens} tokens, estimated with tiktoken); they are truncated "
        "by the reranker."
    )


def generation_metrics_option() -> Any:
    return typer.Option(
        None,
        "--generation-metrics/--no-generation-metrics",
        help=GENERATION_METRICS_HELP,
    )


# Evaluator's default ``context_budget_tokens`` (the CLI does not change it).
GENERATION_CONTEXT_BUDGET_TOKENS = 2000


def resolve_generation_metrics(ws: WorkspaceConfig, flag: bool | None) -> bool:
    """Generation metrics on/off: flag > yaml key > off. Exits 1 if RAGAS is not installed.

    Like a reranker or embedding model whose optional extra is missing, an explicitly
    requested feature fails fast with the install hint instead of silently running without.
    """
    from chunktuner.eval.ragas_bridge import ragas_installed

    enabled = bool(ws_setting(ws, "generation_metrics", flag, False))
    if enabled and not ragas_installed():
        typer.secho(
            "Error: generation metrics need RAGAS, which is not installed. "
            "Install: uv add 'chunktuner[ragas]'",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    return enabled


def confirm_generation_metrics(
    enabled: bool,
    dataset: Any,
    *,
    llm_model: str,
    n_configs: int,
    yes: bool,
    context_budget_tokens: int = GENERATION_CONTEXT_BUDGET_TOKENS,
) -> bool:
    """Return whether generation metrics actually run for ``dataset``.

    The placeholder (trivial) dataset has no real questions: warn and run without them (no
    prompt). Otherwise ask for confirmation with the LLM cost estimate unless ``yes``.
    """
    from chunktuner.eval.cost_estimator import estimate_generation_metrics
    from chunktuner.eval.trivial_dataset import is_trivial

    if not enabled:
        return False
    if is_trivial(dataset):
        warn(
            "Generation metrics skipped: the placeholder dataset has no real questions; "
            "pass --dataset FILE or --generate-dataset."
        )
        return False
    if not yes:
        n_queries = len(dataset.queries)
        calls, tokens, usd = estimate_generation_metrics(
            n_queries, n_configs, llm_model, context_budget_tokens=context_budget_tokens
        )
        typer.confirm(
            f"Generation metrics call LLM {llm_model!r} for {n_queries} queries x "
            f"{n_configs} configs (~{calls} calls, ~{tokens} tokens, ~${usd:.4f} est.; "
            f"{context_budget_tokens}-token context per query). Continue?",
            default=False,
            abort=True,
        )
    return True


def generation_metrics_text(metrics: Any) -> str:
    """``faithfulness=0.900 answer_relevancy=n/a`` for table output."""

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.3f}"

    return (
        f"faithfulness={fmt(metrics.faithfulness)} answer_relevancy={fmt(metrics.answer_relevancy)}"
    )


def warn(msg: str) -> None:
    """Print a warning on stderr (keeps stdout clean for JSON/YAML output)."""
    typer.secho(f"Warning: {msg}", fg=typer.colors.YELLOW, err=True)


def check_dataset_flags(dataset: Path | None, generate_dataset: bool) -> None:
    if dataset is not None and generate_dataset:
        raise typer.BadParameter(
            "--dataset and --generate-dataset are mutually exclusive",
            param_hint="'--dataset' / '--generate-dataset'",
        )


def resolve_eval_dataset(
    docs: list,
    *,
    root: Path,
    dataset: Path | None,
    generate_dataset: bool,
    llm_model: str,
    api_base: str | None,
    api_key: str | None,
    cache_dir: Path,
    yes: bool,
    encoding_name: str = DEFAULT_TOKENIZER_ENCODING,
) -> Any:
    """Return the `EvalDataset` for a CLI run (user file, cached LLM generation, or trivial).

    ``encoding_name`` only affects the token count shown in the generation confirm prompt.
    """
    from chunktuner.eval.cost_estimator import estimate_dataset_generation
    from chunktuner.eval.dataset_sources import (
        DEFAULT_MAX_QUERIES,
        DEFAULT_QUESTIONS_PER_DOC,
        load_or_generate_dataset,
        load_user_dataset,
        trivial_dataset_warning,
    )
    from chunktuner.eval.trivial_dataset import trivial_dataset_for_docs

    check_dataset_flags(dataset, generate_dataset)
    if dataset is not None:
        try:
            ds, warnings = load_user_dataset(dataset, docs, root)
        except (ValueError, OSError) as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from None
        for w in warnings:
            warn(w)
        return ds
    if generate_dataset:

        def _confirm() -> None:
            if yes:
                return
            tokens, cost = estimate_dataset_generation(
                docs,
                llm_model,
                questions_per_doc=DEFAULT_QUESTIONS_PER_DOC,
                max_queries=DEFAULT_MAX_QUERIES,
                encoding_name=encoding_name,
            )
            typer.confirm(
                f"Generating an eval dataset calls LLM {llm_model!r} "
                f"(~{tokens} tokens, ~${cost:.4f} est.). Continue?",
                default=False,
                abort=True,
            )

        try:
            ds, path, hit = load_or_generate_dataset(
                docs,
                llm_model=llm_model,
                cache_dir=cache_dir,
                llm_api_base=api_base,
                llm_api_key=api_key,
                before_generate=_confirm,
            )
        except ValueError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from None
        verb = "Reusing cached" if hit else "Cached new"
        typer.echo(f"{verb} generated dataset ({len(ds.queries)} queries): {path}", err=True)
        if len(ds.queries) < 20:
            warn(f"Only {len(ds.queries)} eval queries (20+ recommended); metrics will be noisy.")
        return ds
    warn(trivial_dataset_warning("--dataset FILE", "--generate-dataset"))
    return trivial_dataset_for_docs(docs)


# ---------------------------------------------------------------------------
# Workspace (.autochunk.yaml) settings
# ---------------------------------------------------------------------------

DEFAULT_USE_CASE = "rag_qa"
USE_CASE_HELP = "Scoring profile (default: use_case in .autochunk.yaml, else rag_qa)"
CONFIG_HELP = "Path to .autochunk.yaml (default: ./.autochunk.yaml if present)"


def max_docs_help(default: int) -> str:
    return f"Max documents to use (default: max_docs in .autochunk.yaml, else {default})"


def ws_setting(ws: WorkspaceConfig, field: str, cli_value: Any, default: Any) -> Any:
    """Resolve a setting: explicit CLI flag > key written in the yaml > command default.

    A key counts as written only if it is present in the loaded yaml (``model_fields_set``),
    so the `WorkspaceConfig` field defaults never override a command's own default.
    """
    if cli_value is not None:
        return cli_value
    if field in ws.model_fields_set:
        return getattr(ws, field)
    return default


def configure_logging(ws: WorkspaceConfig) -> None:
    """Apply ``log_level`` from the yaml to the ``chunktuner`` loggers (only when written)."""
    if "log_level" not in ws.model_fields_set:
        return
    level = logging.getLevelName(str(ws.log_level).upper())
    if not isinstance(level, int):
        typer.secho(
            f"Error: invalid log_level {ws.log_level!r} in .autochunk.yaml "
            "(use DEBUG, INFO, WARNING, ERROR or CRITICAL)",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)
    root = logging.getLogger()
    if not root.handlers:
        # Handler on stderr; third-party loggers keep the root's WARNING level.
        logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("chunktuner").setLevel(level)


def load_workspace(config: Path | None) -> WorkspaceConfig:
    """Load ``.autochunk.yaml`` (``--config`` or cwd) and apply its ``log_level``."""
    path = load_workspace_path(config)
    try:
        ws = load_workspace_config(path)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'config'}: {err['msg']}"
            for err in exc.errors()
        )
        typer.secho(
            f"Error: invalid {path or '.autochunk.yaml'}: {problems}", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=2) from None
    configure_logging(ws)
    return ws


def tokenizer_encoding(ws: WorkspaceConfig) -> str:
    """``tokenizer_encoding`` from the yaml (validated), else ``cl100k_base``."""
    enc = ws_setting(ws, "tokenizer_encoding", None, DEFAULT_TOKENIZER_ENCODING)
    if enc != DEFAULT_TOKENIZER_ENCODING:
        import tiktoken

        try:
            tiktoken.get_encoding(enc)
        except (ValueError, KeyError):
            typer.secho(
                f"Error: unknown tokenizer_encoding {enc!r} in .autochunk.yaml "
                "(any tiktoken encoding, e.g. cl100k_base, o200k_base)",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2) from None
    return enc


def registry_for(
    ws: WorkspaceConfig,
    *,
    llm_model: str | None = None,
    llm_api_base: str | None = None,
    llm_api_key: str | None = None,
) -> StrategyRegistry:
    """Strategy registry using the workspace tokenizer and the ``agentic`` LLM settings.

    Returns the shared ``default_registry`` (never mutated) when the tokenizer is the default
    and no LLM setting is given; otherwise builds a fresh registry.
    """
    enc = tokenizer_encoding(ws)
    has_llm = any(v is not None for v in (llm_model, llm_api_base, llm_api_key))
    if enc == DEFAULT_TOKENIZER_ENCODING and not has_llm:
        from chunktuner.chunking import default_registry

        return default_registry
    from chunktuner.chunking.bootstrap import build_full_registry

    return build_full_registry(
        enc, llm_model=llm_model, llm_api_base=llm_api_base, llm_api_key=llm_api_key
    )


def strip_patterns_for(ws: WorkspaceConfig) -> list[str]:
    """The yaml ``strip_patterns``; exit 2 on an invalid regex."""
    patterns = list(ws.strip_patterns or [])
    for pat in patterns:
        try:
            re.compile(pat)
        except re.error as exc:
            typer.secho(
                f"Error: invalid strip_patterns regex {pat!r} in .autochunk.yaml: {exc}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2) from None
    return patterns


def file_ingestor(root: Path, ws: WorkspaceConfig) -> Any:
    """`FileIngestor` for ``root`` applying the yaml ``strip_patterns`` (validated)."""
    from chunktuner.ingestion.file_ingestor import FileIngestor

    return FileIngestor(root=root, strip_patterns=strip_patterns_for(ws))


def ingest_corpus(path: Path, ws: WorkspaceConfig) -> tuple[list[Document], Path]:
    """Ingest ``path`` (file or directory) with workspace settings; returns ``(docs, root)``."""
    root = path.resolve().parent if path.is_file() else path.resolve()
    fi = file_ingestor(root, ws)
    docs = fi.ingest_path(path) if path.is_file() else fi.ingest_dir(path)
    return docs, root


PATH_OR_URL_HELP = "File, directory or http(s) URL"
REPO_HELP = (
    "Treat a local directory as a code repository (skips node_modules, .git, build dirs, *.min.js)"
)


def _validate_path_or_url(ctx: typer.Context, param: typer.CallbackParam, value: str) -> str:
    """Leave http(s) URLs alone; otherwise the ``Path(exists=True)`` check, same message."""
    if value is None or ctx.resilient_parsing or is_url(value):
        return value
    # typer.BadParameter, not click's: typer>=0.29 vendors click, so a BadParameter from the
    # standalone click package would escape as a traceback. The wording matches what
    # ``Path(exists=True)`` prints with the installed typer: "Path" with standalone click,
    # "path" with typer's vendored click (0.29+).
    if not os.path.exists(value):
        vendored = typer.BadParameter.__module__.startswith("typer.")
        label = "path" if vendored else "Path"
        raise typer.BadParameter(f"{label} {value!r} does not exist.")
    return value


def path_or_url_argument(help: str = PATH_OR_URL_HELP) -> Any:
    """Corpus argument: an existing local path (same error as ``exists=True``) or a URL."""
    return typer.Argument(..., help=help, callback=_validate_path_or_url)


def repo_option() -> Any:
    return typer.Option(False, "--repo", help=REPO_HELP)


def _fail(msg: str, code: int) -> NoReturn:
    typer.secho(f"Error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=code)


def check_repo_target(target: str, repo: bool) -> None:
    """Exit 2 when ``--repo`` is given a URL or anything but a local directory."""
    if not repo:
        return
    if is_url(target):
        _fail("--repo takes a local directory; clone the repository first.", 2)
    if not Path(target).is_dir():
        _fail(f"--repo takes a local directory; {target} is not a directory.", 2)


def fetch_url(url: str, ws: WorkspaceConfig) -> Document:
    """Fetch ``url`` through the SSRF guard (always on); exit 1 on any fetch error."""
    ingestor = URLIngestor(strip_patterns=strip_patterns_for(ws))
    try:
        return ingestor.ingest_url(url)
    except (ValueError, ImportError) as exc:  # URLGuardError is a ValueError
        _fail(f"could not fetch {url}: {exc}", 1)


def ingest_repo(path: Path, ws: WorkspaceConfig) -> list[Document]:
    """`RepoIngestor` docs for the local directory ``path`` (yaml ``strip_patterns``)."""
    from chunktuner.ingestion.repo_ingestor import RepoIngestor

    return RepoIngestor(strip_patterns=strip_patterns_for(ws)).ingest_repo(path)


def ingest_target(
    target: str, ws: WorkspaceConfig, *, repo: bool = False
) -> tuple[list[Document], Path, Path | str]:
    """Ingest a CLI corpus argument; returns ``(docs, root, label)``.

    An http(s) URL is fetched into one document (root: the current directory, used only for
    dataset paths); ``repo`` walks a local directory with `RepoIngestor`; anything else goes
    through `ingest_corpus` unchanged. ``label`` is how messages name the corpus.
    """
    check_repo_target(target, repo)
    if is_url(target):
        return [fetch_url(target, ws)], Path.cwd(), target
    path = Path(target)
    if repo:
        return ingest_repo(path, ws), path.resolve(), path
    docs, root = ingest_corpus(path, ws)
    return docs, root, path


def check_strategy_names(names: list[str], registry: StrategyRegistry) -> None:
    """Exit 2 on an unknown strategy name (same message as ``compare``)."""
    for n in names:
        try:
            registry.get(n)
        except KeyError:
            available = sorted(registry.names())
            typer.secho(
                f"Unknown strategy {n!r}. Available: {available}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(2) from None


# Strategies never suggested for skipped docs (explicit-only fallbacks; see AutoTuner).
_NO_SUGGEST = frozenset({"late_chunking"})


def cli_strategies_hint(names: list[str]) -> str:
    return "--strategies " + ",".join(names)


def filter_supported_docs(
    docs: list[Document],
    names: list[str],
    registry: StrategyRegistry,
    *,
    hint: Callable[[list[str]], str] = cli_strategies_hint,
) -> tuple[list[Document], list[str]]:
    """Keep docs whose content_type every strategy in ``names`` supports.

    Returns ``(kept, messages)`` with one message per skipped content type, suggesting the
    registered strategies that do support it. Order of ``docs`` is preserved. Shared by the
    CLI (``evaluate`` / ``compare`` / ``recommend``) and the MCP service.
    """
    supported: set[str] | None = None
    for n in names:
        types = set(registry.get(n).supported_content_types)
        supported = types if supported is None else supported & types
    if supported is None:
        return list(docs), []
    kept = [d for d in docs if d.content_type in supported]
    skipped: dict[str, int] = {}
    for d in docs:
        if d.content_type not in supported:
            skipped[d.content_type] = skipped.get(d.content_type, 0) + 1
    messages = []
    for ct, count in skipped.items():
        msg = f"Skipped {count} {ct} file(s) not supported by {', '.join(names)}"
        alternatives = [s for s in registry.names(ct) if s not in _NO_SUGGEST]
        if alternatives:
            msg += f"; run with {hint(alternatives)} for {ct}."
        else:
            msg += f"; no registered strategy supports {ct}."
        messages.append(msg)
    return kept, messages


def select_supported_docs(
    docs: list[Document], names: list[str], registry: StrategyRegistry, path: Path | str
) -> list[Document]:
    """CLI wrapper of `filter_supported_docs`: warn on skips, exit 1 if nothing remains."""
    if not docs:
        from chunktuner.ingestion.file_ingestor import FileIngestor

        exts = ", ".join(sorted(FileIngestor.SUPPORTED_EXTENSIONS))
        typer.secho(
            f"No supported documents found in {path}.\nSupported extensions: {exts}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    kept, messages = filter_supported_docs(docs, names, registry)
    if not kept:
        typer.secho(
            f"Error: no documents in {path} are supported by {', '.join(names)}.",
            fg=typer.colors.RED,
            err=True,
        )
        for m in messages:
            typer.echo(m, err=True)
        raise typer.Exit(code=1)
    for m in messages:
        warn(m)
    return kept


def check_token_budget(
    ws: WorkspaceConfig,
    docs: list[Document],
    names: list[str],
    param_grid: dict[str, list[dict]],
    *,
    embedding_model: str | None,
    yes: bool,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> None:
    """Enforce ``max_tokens_per_run`` (only when written in the yaml).

    Skipped for bm25 (embeds nothing) and ``local:<id>`` models (no API cost).

    Uses the same `CostEstimator` total (and workspace tokenizer) as ``chunk-tune estimate``.
    Over the cap: exit 1, or with ``--yes`` warn and continue.
    """
    from chunktuner.eval.embeddings import is_local_embedding_spec

    if (
        "max_tokens_per_run" not in ws.model_fields_set
        or retrieval_mode == "bm25"
        or is_local_embedding_spec(embedding_model)
    ):
        return
    from chunktuner.eval.cost_estimator import CostEstimator

    est = CostEstimator(encoding_name=tokenizer_encoding(ws)).estimate(
        docs, names, param_grid, embedding_model or DEFAULT_EMBEDDING_MODEL
    )
    cap = ws.max_tokens_per_run
    if est.total_tokens <= cap:
        return
    msg = (
        f"estimated {est.total_tokens} embedding tokens exceeds max_tokens_per_run={cap} "
        "in .autochunk.yaml (see `chunk-tune estimate`)."
    )
    if yes:
        warn(f"{msg} Continuing because --yes was given.")
        return
    typer.secho(
        f"Error: {msg} Reduce --max-docs / --strategies, raise the cap, or pass --yes.",
        fg=typer.colors.RED,
        err=True,
    )
    raise typer.Exit(code=1)


def baseline_unsupported(tuner: Any, content_type: str, docs: list[Document]) -> str | None:
    """Message if the tuner's baseline for ``content_type`` cannot chunk every doc type.

    Only relevant for mixed (all supported) content types, e.g. markdown + pdf with
    ``structural_semantic``: the ``fixed_tokens`` baseline would fail on the pdf docs.
    """
    types = {d.content_type for d in docs}
    if len(types) <= 1:
        return None
    cfg = tuner._baseline_config(content_type)
    if cfg is None:
        return None
    missing = sorted(types - set(tuner.strategies.get(cfg.name).supported_content_types))
    if not missing:
        return None
    return (
        f"Baseline {cfg.name} skipped: it does not support content_type "
        f"{', '.join(missing)} present in the corpus."
    )
