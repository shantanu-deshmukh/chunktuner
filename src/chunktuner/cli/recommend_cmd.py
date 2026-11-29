"""``chunk-tune recommend`` — full grid + best config."""

from pathlib import Path
from typing import cast

import typer

from chunktuner.cli.common import (
    CONFIG_HELP,
    DATASET_HELP,
    DEFAULT_USE_CASE,
    GENERATE_DATASET_HELP,
    NO_CACHE_HELP,
    TOP_K_HELP,
    USE_CASE_HELP,
    baseline_unsupported,
    build_embedding,
    build_retrieval,
    check_dataset_flags,
    check_strategy_names,
    check_token_budget,
    confirm_generation_metrics,
    embedding_mode_option,
    emit_output,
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
    warn,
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
from chunktuner.models import EmbeddingMode, RetrievalMode, RetrievalScope, UseCase
from chunktuner.tuner.auto_tuner import AutoTuner


def register(app: typer.Typer) -> None:
    @app.command("recommend")
    def recommend_cmd(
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
        embedding_model: str | None = typer.Option(None, "--embedding-model"),
        api_base: str | None = typer.Option(
            None,
            "--api-base",
            help=(
                "Custom base URL for an OpenAI-compatible API. Overrides api_base in "
                ".autochunk.yaml and CHUNKTUNER_API_BASE. Examples: http://localhost:1234/v1 "
                "(LM Studio), http://localhost:11434/v1 (Ollama)."
            ),
        ),
        api_key: str | None = typer.Option(
            None,
            "--api-key",
            help=(
                "API key for the provider. Overrides api_key in .autochunk.yaml and "
                "CHUNKTUNER_API_KEY. For LM Studio any non-empty string is accepted."
            ),
        ),
        llm_model: str | None = typer.Option(
            None,
            "--llm-model",
            help=(
                "LLM for agentic strategy and generation metrics. Defaults to llm_model in "
                ".autochunk.yaml. Examples: claude-3-haiku-20240307, gemini/gemini-1.5-flash, "
                "openai/llama-3.2-3b-instruct (with --api-base for local servers)."
            ),
        ),
        yes: bool = typer.Option(False, "--yes"),
        no_baseline: bool = typer.Option(False, "--no-baseline"),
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
        """Run tuner and print the best chunking configuration."""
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
        tuner = AutoTuner(registry, ev, scorer, encoding_name=tokenizer_encoding(ws))
        # Every remaining doc is supported by every strategy in ``names``; the tuner's
        # content type (strategy selection, baseline, Recommendation.content_type) is the
        # first remaining doc's, as before. Mixed supported types (e.g. markdown + text)
        # are evaluated together.
        content_type = docs[0].content_type
        baseline = not no_baseline
        if baseline:
            bl_msg = baseline_unsupported(tuner, content_type, docs)
            if bl_msg:
                warn(bl_msg)
                baseline = False
        gen_metrics = confirm_generation_metrics(
            gen_metrics,
            ds,
            llm_model=resolved_llm_model,
            n_configs=_config_count(tuner, names, content_type, baseline=baseline),
            yes=yes,
        )
        # Off for the placeholder dataset (warned above): the evaluator then stays silent.
        ev.enable_generation_metrics = ev.enable_generation_metrics and gen_metrics
        rec = tuner.recommend(
            docs,
            cast(UseCase, use_case),
            content_type=content_type,
            strategies=names,
            max_docs=max_docs,
            baseline=baseline,
            dataset=ds,
        )
        emit_output(rec, output_format)
        if gen_metrics and output_format == "table":
            typer.echo(f"Generation metrics (best): {generation_metrics_text(rec.best.metrics)}")
            if rec.baseline is not None:
                bl_text = generation_metrics_text(rec.baseline.metrics)
                typer.echo(f"Generation metrics (baseline): {bl_text}")
        warn_reranker_overflow([*rec.ranked, rec.baseline], rr)


def _config_count(tuner: AutoTuner, names: list[str], content_type: str, *, baseline: bool) -> int:
    """Configs ``AutoTuner.recommend`` evaluates: baseline + default grids minus the baseline."""
    bl_cfg = tuner._baseline_config(content_type) if baseline else None
    count = 1 if bl_cfg is not None else 0
    for name in names:
        for params in tuner.strategies.get(name).default_param_grid():
            if bl_cfg is not None and name == bl_cfg.name and dict(params) == bl_cfg.params:
                continue
            count += 1
    return count
