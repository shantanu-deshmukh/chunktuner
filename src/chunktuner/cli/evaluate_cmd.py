"""``chunk-tune evaluate`` — run metrics for each strategy/config."""

from pathlib import Path
from typing import cast

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn

from chunktuner.cli.common import (
    CONFIG_HELP,
    DATASET_HELP,
    DEFAULT_USE_CASE,
    GENERATE_DATASET_HELP,
    NO_CACHE_HELP,
    TOP_K_HELP,
    USE_CASE_HELP,
    build_embedding,
    build_retrieval,
    check_dataset_flags,
    check_strategy_names,
    check_token_budget,
    confirm_generation_metrics,
    embedding_mode_option,
    generation_metrics_option,
    generation_metrics_text,
    ingest_corpus,
    load_workspace,
    max_docs_help,
    registry_for,
    reranker_option,
    resolve_embedding_mode,
    resolve_embedding_model,
    resolve_eval_dataset,
    resolve_generation_metrics,
    resolve_retrieval,
    retrieval_mode_option,
    retrieval_scope_option,
    select_supported_docs,
    tokenizer_encoding,
    warn_reranker_overflow,
    ws_setting,
)
from chunktuner.config import (
    resolve_provider_config,
    workspace_cache_dir,
)
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.score_calculator import ScoreCalculator
from chunktuner.ingestion.file_ingestor import FileIngestor
from chunktuner.models import ChunkConfig, EmbeddingMode, RetrievalMode, RetrievalScope, UseCase


def register(app: typer.Typer) -> None:
    @app.command("evaluate")
    def evaluate_cmd(
        path: Path = typer.Argument(..., exists=True),
        strategies: str = typer.Option(
            "fixed_tokens,recursive_character",
            "--strategies",
        ),
        use_case: str | None = typer.Option(None, "--use-case", help=USE_CASE_HELP),
        max_docs: int | None = typer.Option(None, "--max-docs", help=max_docs_help(20)),
        top_k: int = typer.Option(5, "--top-k", help=TOP_K_HELP),
        config: Path | None = typer.Option(None, "--config", help=CONFIG_HELP),
        output_format: str = typer.Option("table", "--output-format"),
        embedding_model: str | None = typer.Option(
            None,
            "--embedding-model",
            help=(
                "If set, calls LiteLLM (paid); local:<hf-model-id> runs locally with "
                "sentence-transformers ('late' extra). Omit to use dummy embeddings."
            ),
        ),
        api_base: str | None = typer.Option(
            None,
            "--api-base",
            help="Custom OpenAI-compatible API base URL (LM Studio, Ollama, Azure, etc.).",
        ),
        api_key: str | None = typer.Option(
            None,
            "--api-key",
            help="API key for the embedding provider (overrides env / workspace).",
        ),
        llm_model: str | None = typer.Option(
            None,
            "--llm-model",
            help=(
                "LLM for the agentic strategy and generation-related paths; defaults to "
                "llm_model in .autochunk.yaml."
            ),
        ),
        yes: bool = typer.Option(
            False, "--yes", help="Skip confirmation for paid embedding / LLM calls"
        ),
        dataset: Path | None = typer.Option(
            None, "--dataset", exists=True, dir_okay=False, help=DATASET_HELP
        ),
        generate_dataset: bool = typer.Option(
            False, "--generate-dataset", help=GENERATE_DATASET_HELP
        ),
        retrieval_scope: str = retrieval_scope_option(),
        retrieval_mode: str | None = retrieval_mode_option(),
        reranker: str | None = reranker_option(),
        embedding_mode: str | None = embedding_mode_option(),
        no_cache: bool = typer.Option(False, "--no-cache", help=NO_CACHE_HELP),
        generation_metrics: bool | None = generation_metrics_option(),
    ) -> None:
        """Evaluate chunking strategies (dummy embeddings by default)."""
        check_dataset_flags(dataset, generate_dataset)
        ws = load_workspace(config)
        use_case = ws_setting(ws, "use_case", use_case, DEFAULT_USE_CASE)
        max_docs = ws_setting(ws, "max_docs", max_docs, 20)
        resolved_api_base, resolved_api_key = resolve_provider_config(ws)
        resolved_api_base = api_base or resolved_api_base
        resolved_api_key = api_key or resolved_api_key
        resolved_llm_model = llm_model if llm_model is not None else ws.llm_model
        registry = registry_for(
            ws,
            llm_model=resolved_llm_model,
            llm_api_base=resolved_api_base,
            llm_api_key=resolved_api_key,
        )
        names = [s.strip() for s in strategies.split(",") if s.strip()]
        check_strategy_names(names, registry)
        mode, rerank_spec = resolve_retrieval(ws, retrieval_mode, reranker)
        emb_mode = resolve_embedding_mode(ws, embedding_mode, mode)
        resolved_embedding_model = resolve_embedding_model(ws, embedding_model)
        rr = build_retrieval(mode, rerank_spec, yes=yes)
        gen_metrics = resolve_generation_metrics(ws, generation_metrics)
        cache_dir = workspace_cache_dir(ws)

        embed_fn = build_embedding(
            resolved_embedding_model,
            emb_mode,
            api_base=resolved_api_base,
            api_key=resolved_api_key,
            cache_dir=cache_dir,
            no_cache=no_cache,
            yes=yes,
        )
        docs, root = ingest_corpus(path, ws)
        if not docs:
            exts = ", ".join(sorted(FileIngestor.SUPPORTED_EXTENSIONS))
            typer.secho(
                f"No supported documents found in {path}.\nSupported extensions: {exts}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        docs = select_supported_docs(docs, names, registry, path)[:max_docs]
        check_token_budget(
            ws,
            docs,
            names,
            {n: registry.get(n).default_param_grid() for n in names},
            embedding_model=resolved_embedding_model,
            yes=yes,
            retrieval_mode=mode,
        )
        ds = resolve_eval_dataset(
            docs,
            root=root,
            dataset=dataset,
            generate_dataset=generate_dataset,
            llm_model=resolved_llm_model,
            api_base=resolved_api_base,
            api_key=resolved_api_key,
            cache_dir=cache_dir,
            yes=yes,
            encoding_name=tokenizer_encoding(ws),
        )
        total_jobs = sum(len(registry.get(n).default_param_grid()) for n in names)
        gen_metrics = confirm_generation_metrics(
            gen_metrics, ds, llm_model=resolved_llm_model, n_configs=total_jobs, yes=yes
        )
        scorer = ScoreCalculator(
            cast(UseCase, use_case), retrieval_scope=cast(RetrievalScope, retrieval_scope)
        )
        ev = Evaluator(
            embed_fn,
            top_k=top_k or ws.top_k,
            encoding_name=tokenizer_encoding(ws),
            llm_answer_model=resolved_llm_model,
            llm_api_base=resolved_api_base,
            llm_api_key=resolved_api_key,
            retrieval_scope=cast(RetrievalScope, retrieval_scope),
            retrieval_mode=cast(RetrievalMode, mode),
            reranker=rr,
            embedding_mode=cast(EmbeddingMode, emb_mode),
            enable_generation_metrics=gen_metrics,
        )
        results = []
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            transient=True,
        ) as progress:
            task_id = progress.add_task("Evaluating...", total=total_jobs)
            for n in names:
                strat = registry.get(n)
                for params in strat.default_param_grid():
                    progress.update(task_id, description=f"Evaluating {n} {params!r}...")
                    cfg = ChunkConfig(name=n, params=dict(params))
                    results.append(ev.evaluate(strat, cfg, docs, ds, scorer=scorer))
                    progress.advance(task_id)
        if output_format == "json":
            typer.echo(__import__("json").dumps([r.model_dump() for r in results], indent=2))
        elif output_format == "yaml":
            typer.echo(
                __import__("yaml").safe_dump(
                    [r.model_dump() for r in results],
                    sort_keys=False,
                )
            )
        else:
            for r in results:
                line = (
                    f"{r.strategy_name} {r.config.params} score={r.score:.4f} "
                    f"recall={r.metrics.token_recall:.3f} iou={r.metrics.token_iou:.3f}"
                )
                if gen_metrics:
                    line += " " + generation_metrics_text(r.metrics)
                typer.echo(line)
        warn_reranker_overflow(results, rr)
