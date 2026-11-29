"""``chunk-tune estimate`` — dry-run cost estimate."""

from pathlib import Path

import typer

from chunktuner.cli.common import (
    CONFIG_HELP,
    GENERATION_CONTEXT_BUDGET_TOKENS,
    USE_CASE_HELP,
    check_strategy_names,
    embedding_mode_option,
    ingest_target,
    is_paid_reranker_spec,
    load_workspace,
    max_docs_help,
    path_or_url_argument,
    registry_for,
    repo_option,
    reranker_option,
    resolve_embedding_mode,
    resolve_retrieval,
    retrieval_mode_option,
    select_supported_docs,
    tokenizer_encoding,
    validate_output_format,
    validate_use_case,
    ws_setting,
)
from chunktuner.config import DEFAULT_EMBEDDING_MODEL
from chunktuner.eval.cost_estimator import CostEstimator
from chunktuner.eval.embeddings import is_local_embedding_spec

# Evaluator's default ``rerank_candidates`` (the CLI does not change it).
RERANK_CANDIDATES = 20


def register(app: typer.Typer) -> None:
    @app.command("estimate")
    def estimate_cmd(
        path: str = path_or_url_argument(),
        repo: bool = repo_option(),
        strategies: str = typer.Option(
            "fixed_tokens,recursive_character",
            "--strategies",
            help="Comma-separated strategy names",
        ),
        use_case: str | None = typer.Option(
            None, "--use-case", help=f"{USE_CASE_HELP} (does not affect the estimate)"
        ),
        max_docs: int | None = typer.Option(None, "--max-docs", help=max_docs_help(100)),
        config: Path | None = typer.Option(None, "--config", help=CONFIG_HELP),
        output_format: str = typer.Option("table", "--output-format"),
        generate_dataset: bool = typer.Option(
            False,
            "--generate-dataset",
            help=(
                "Estimate LLM eval-dataset generation (as run by --generate-dataset on "
                "evaluate/compare/recommend) with the configured LLM model."
            ),
        ),
        llm_model: str | None = typer.Option(
            None,
            "--llm-model",
            help="LLM for dataset generation / generation metrics; default: workspace llm_model.",
        ),
        generation_metrics: bool | None = typer.Option(
            None,
            "--generation-metrics/--no-generation-metrics",
            help=(
                "Estimate RAGAS generation metrics (as run by --generation-metrics on "
                "evaluate/compare/recommend; default: generation_metrics in .autochunk.yaml) "
                "with the configured LLM model, for the dataset-generation query budget."
            ),
        ),
        retrieval_mode: str | None = retrieval_mode_option(),
        reranker: str | None = reranker_option(),
        embedding_mode: str | None = embedding_mode_option(),
    ) -> None:
        """Estimate tokens, cost, and wall time (no API calls).

        Like evaluate, skips docs whose content type a selected strategy does not support.
        """
        validate_output_format(output_format)
        ws = load_workspace(config)
        max_docs = ws_setting(ws, "max_docs", max_docs, 100)
        if use_case is not None:
            validate_use_case(use_case)
        # Flag > yaml key > off. No RAGAS check: the estimate makes no generation calls.
        gen_metrics = bool(ws_setting(ws, "generation_metrics", generation_metrics, False))
        resolved_llm_model = llm_model or ws.llm_model
        registry = registry_for(ws)
        names = [s.strip() for s in strategies.split(",") if s.strip()]
        check_strategy_names(names, registry)
        mode, rerank_spec = resolve_retrieval(ws, retrieval_mode, reranker)
        emb_mode = resolve_embedding_mode(ws, embedding_mode, mode)
        docs, _root, corpus = ingest_target(path, ws, repo=repo)
        # Same doc selection as evaluate/compare/recommend: skip unsupported content types
        # (warning on stderr), exit 1 if none remain, then cap at max_docs.
        docs = select_supported_docs(docs, names, registry, corpus)[:max_docs]
        param_grid: dict[str, list[dict]] = {}
        for n in names:
            param_grid[n] = registry.get(n).default_param_grid()
        est = CostEstimator(encoding_name=tokenizer_encoding(ws)).estimate(
            docs,
            names,
            param_grid,
            ws.embedding_model or DEFAULT_EMBEDDING_MODEL,
            generate_dataset=True,
            llm_model=resolved_llm_model if generate_dataset else None,
            generation_metrics=gen_metrics,
            generation_model=resolved_llm_model if gen_metrics else None,
            context_budget_tokens=GENERATION_CONTEXT_BUDGET_TOKENS,
        )
        notes: list[str] = []
        if mode == "bm25":
            # BM25 ranks lexically: no chunk or query is embedded.
            est = est.model_copy(
                update={
                    "total_tokens": 0,
                    "embedding_cost_usd": 0.0,
                    "estimated_wall_time_min": 0.0,
                }
            )
            notes.append("Retrieval mode bm25: no embedding calls are made.")
        elif is_local_embedding_spec(ws.embedding_model):
            # local:<hf-id> runs sentence-transformers on this machine: no API cost.
            est = est.model_copy(update={"embedding_cost_usd": 0.0})
            notes.append(f"Embedding model {ws.embedding_model}: runs locally, no API cost.")
        if emb_mode == "contextualized":
            notes.append(
                "Embedding mode contextualized: each document's chunks are embedded together "
                "(late chunking for local:<hf-id> models; a contextualized LiteLLM model "
                "otherwise)."
            )
        if is_paid_reranker_spec(rerank_spec):
            notes.append(
                f"Rerank requests (est., {rerank_spec}): ~1 per eval query per config "
                f"({est.strategy_configs} configs), up to {2 * RERANK_CANDIDATES} documents each "
                f"(top {RERANK_CANDIDATES} per document plus top {RERANK_CANDIDATES} corpus-wide) "
                "(no price: LiteLLM has no rerank pricing table)."
            )
        if gen_metrics:
            notes.append(
                "Generation metrics: per eval query per config, 1 answer + RAGAS judge LLM calls "
                f"({GENERATION_CONTEXT_BUDGET_TOKENS}-token context); answer_relevancy also "
                "embeds ~4 short texts per query with the embedding model (not counted above)."
            )
        if output_format == "json":
            typer.echo(est.model_dump_json(indent=2, exclude_none=True))
        elif output_format == "yaml":
            typer.echo(
                __import__("yaml").safe_dump(est.model_dump(exclude_none=True), sort_keys=False)
            )
        else:
            typer.echo(f"Total embedding tokens (est.): {est.total_tokens}")
            typer.echo(f"Embedding cost (USD est.): {est.embedding_cost_usd}")
            typer.echo(f"LLM dataset cost (USD est.): {est.llm_cost_usd}")
            if est.llm_dataset_tokens is not None:
                typer.echo(f"LLM dataset tokens (est., {est.llm_model}): {est.llm_dataset_tokens}")
            if est.generation_llm_calls is not None:
                typer.echo(f"Generation metrics LLM calls (est.): {est.generation_llm_calls}")
                typer.echo(
                    f"Generation metrics tokens (est., {est.generation_model}): "
                    f"{est.generation_tokens}"
                )
                typer.echo(f"Generation metrics cost (USD est.): {est.generation_cost_usd}")
            typer.echo(f"Wall time (min est.): {est.estimated_wall_time_min}")
            typer.echo(f"Strategy-config combinations: {est.strategy_configs}")
        for note in notes:
            # Table mode: on stdout with the estimate; json / yaml: on stderr (stdout parses).
            typer.echo(note, err=output_format != "table")
