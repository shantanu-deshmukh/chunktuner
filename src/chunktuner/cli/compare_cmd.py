"""``chunk-tune compare`` — side-by-side strategy comparison."""

from pathlib import Path
from typing import cast

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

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
    ingest_target,
    load_workspace,
    max_docs_help,
    path_or_url_argument,
    registry_for,
    repo_option,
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
    validate_use_case,
    warn_reranker_overflow,
    ws_setting,
)
from chunktuner.config import (
    resolve_provider_config,
    workspace_cache_dir,
)
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.score_calculator import ScoreCalculator
from chunktuner.models import ChunkConfig, EmbeddingMode, RetrievalMode, RetrievalScope, UseCase

console = Console()


def register(app: typer.Typer) -> None:
    @app.command("compare")
    def compare_cmd(
        path: str = path_or_url_argument(),
        repo: bool = repo_option(),
        strategies: str = typer.Option(..., "--strategies", help="Comma-separated names"),
        use_case: str | None = typer.Option(None, "--use-case", help=USE_CASE_HELP),
        max_docs: int | None = typer.Option(None, "--max-docs", help=max_docs_help(15)),
        top_k: int = typer.Option(5, "--top-k", help=TOP_K_HELP),
        config: Path | None = typer.Option(None, "--config", help=CONFIG_HELP),
        report: Path | None = typer.Option(None, "--report", help="Write Markdown report path"),
        embedding_model: str | None = typer.Option(None, "--embedding-model"),
        api_base: str | None = typer.Option(None, "--api-base"),
        api_key: str | None = typer.Option(None, "--api-key"),
        llm_model: str | None = typer.Option(None, "--llm-model"),
        yes: bool = typer.Option(False, "--yes"),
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
        """Compare a small set of strategies on the same corpus."""
        check_dataset_flags(dataset, generate_dataset)
        ws = load_workspace(config)
        use_case = ws_setting(ws, "use_case", use_case, DEFAULT_USE_CASE)
        validate_use_case(use_case)
        max_docs = ws_setting(ws, "max_docs", max_docs, 15)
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
        if not names:
            typer.echo("Provide at least one strategy in --strategies", err=True)
            raise typer.Exit(2)
        check_strategy_names(names, registry)
        mode, rerank_spec = resolve_retrieval(ws, retrieval_mode, reranker)
        emb_mode = resolve_embedding_mode(ws, embedding_mode, mode)
        resolved_embedding_model = resolve_embedding_model(ws, embedding_model)
        rr = build_retrieval(mode, rerank_spec, yes=yes)
        gen_metrics = resolve_generation_metrics(ws, generation_metrics)
        cache_dir = workspace_cache_dir(ws)

        embed = build_embedding(
            resolved_embedding_model,
            emb_mode,
            api_base=resolved_api_base,
            api_key=resolved_api_key,
            cache_dir=cache_dir,
            no_cache=no_cache,
            yes=yes,
        )
        docs, root, corpus = ingest_target(path, ws, repo=repo)
        docs = select_supported_docs(docs, names, registry, corpus)[:max_docs]
        # compare runs only the first config of each strategy's default grid.
        check_token_budget(
            ws,
            docs,
            names,
            {n: registry.get(n).default_param_grid()[:1] for n in names},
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
        gen_metrics = confirm_generation_metrics(
            gen_metrics, ds, llm_model=resolved_llm_model, n_configs=len(names), yes=yes
        )
        scorer = ScoreCalculator(
            cast(UseCase, use_case), retrieval_scope=cast(RetrievalScope, retrieval_scope)
        )
        ev = Evaluator(
            embed,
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
        rows = []
        results = []
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            transient=True,
        ) as progress:
            tid = progress.add_task("Comparing...", total=len(names))
            for n in names:
                progress.update(tid, description=f"Comparing {n}...")
                strat = registry.get(n)
                cfg = ChunkConfig(name=n, params=strat.default_param_grid()[0])
                res = ev.evaluate(strat, cfg, docs, ds, scorer=scorer)
                results.append(res)
                row = {
                    "strategy": n,
                    "score": round(res.score, 4),
                    "token_recall": round(res.metrics.token_recall, 4),
                    "mrr": round(res.metrics.mrr, 4),
                }
                if gen_metrics:
                    for key in ("faithfulness", "answer_relevancy"):
                        v = getattr(res.metrics, key)
                        row[key] = "n/a" if v is None else round(v, 4)
                row["params"] = str(cfg.params)
                rows.append(row)
                progress.advance(tid)
        table = Table(title="Strategy comparison")
        for key in rows[0].keys():
            table.add_column(key)
        for r in rows:
            table.add_row(*[str(r[k]) for k in rows[0].keys()])
        console.print(table)
        if report:
            lines = [
                "# Chunking comparison\n",
                f"Path: `{corpus}`\n\n",
                "| " + " | ".join(rows[0].keys()) + " |\n",
            ]
            lines.append("| " + " | ".join("---" for _ in rows[0]) + " |\n")
            for r in rows:
                lines.append("| " + " | ".join(str(r[k]) for k in rows[0].keys()) + " |\n")
            report.write_text("".join(lines), encoding="utf-8")
            typer.echo(f"Wrote {report}")
        warn_reranker_overflow(results, rr)
