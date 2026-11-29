# FAQ

## Cost and API keys

### Does chunktuner send my documents to any server?

Only if **you** configure a cloud model: an embedding model (e.g. via `LiteLLMEmbeddingFunction`, or CLI/workspace `embedding_model` resolved to a non-empty LiteLLM id, which calls your provider), a LiteLLM reranker, or an LLM for the `agentic` strategy, generated eval datasets or RAGAS metrics. With `DummyEmbeddingFunction` (no resolved embedding model from CLI or YAML) or a local model (`embedding_model: local:<hf-model-id>`, sentence-transformers, which downloads the model on first use; or one you configure in code), scoring runs locally. The `estimate` CLI command performs a structural/token estimate and does **not** call embedding APIs.

### How much does a real run cost?

Run `chunk-tune estimate ./my_docs` first — it reports token counts and a cost estimate (see `chunktuner.eval.cost_estimator`). Actual spend depends on your provider and model.

### Does the CLI cache embeddings automatically?

Yes, for real embedding models. `chunk-tune evaluate`, `compare` and `recommend` (and the MCP `evaluate_chunking` / `recommend_config` tools) wrap the embedding function in `CachedEmbeddingFunction`, backed by `<cache_dir>/chunktuner_cache.sqlite` (workspace `cache_dir`, default `~/.cache/chunktuner`). Cached vectors are exact copies, so results are the same with or without the cache. Pass `--no-cache` (MCP: `use_cache: false`) to turn it off. Dummy embeddings are never cached. With `--embedding-mode contextualized` (MCP: `embedding_mode`), vectors go to the same database under a key built from the model, the document's hash, all chunk spans of that document and the chunk's span, so a chunk is reused only when its document and chunking are unchanged. `chunk-tune cache stats|clear` inspects or clears the database. For your own code, the library exposes `EmbeddingCache` and `CachedEmbeddingFunction` (`chunktuner.cache`); see [Python API](python_api.md).

## Comparison

### How is chunktuner different from "just using LangChain's splitter"?

Frameworks ship splitters; chunktuner **benchmarks** registered strategies on your corpus using retrieval metrics and a tunable score profile (`ScoreCalculator`). See [integrations — LangChain](integrations/langchain.md).

### Does it replace RAGAS?

No. chunktuner uses RAGAS for the opt-in generation metrics `faithfulness` and `answer_relevancy` (`--generation-metrics`, MCP / HTTP `generation_metrics`, Python `Evaluator(enable_generation_metrics=True)`; needs the `ragas` extra), judged by your configured `llm_model`. They are report-only and do not change the default scores. RAGAS does not replace multi-strategy search; chunktuner ranks `(strategy, params)` combinations.

## Strategies

### Which strategy should I try first?

Use `chunk-tune analyze ./my_docs`: it prints a **`heuristic_starting_strategy`** field based on the sampled file (see `src/chunktuner/cli/analyze_cmd.py`). In general: `recursive_character` is a solid text/markdown baseline; `markdown_semantic` needs the `semantic` extra (`semchunk`); `code_ast` needs the `code` extra (tree-sitter). For **ingesting** PDF/DOCX/PPTX files, `FileIngestor` uses Docling when the `docling` extra is installed (`src/chunktuner/ingestion/file_ingestor.py`).

### What is the baseline to beat?

When baseline mode is enabled (default), `AutoTuner.recommend` evaluates `fixed_tokens` with `max_tokens=512` and `overlap_tokens=0` first (for code, `code_window` with `max_tokens=512` and `overlap_lines=0`) (`src/chunktuner/tuner/auto_tuner.py`). CLI `recommend` exposes `--no-baseline` to skip that run.

## MCP

### Is the MCP server safe to give filesystem access?

Tools that take a `path` argument resolve it under `CHUNK_TUNER_BASE_DIR` via `chunktuner.api.security.require_under_base` (see `src/chunktuner/mcp/service.py`). Paths outside the base directory are rejected. http(s) URLs are rejected unless the server runs with `CHUNK_TUNER_ALLOW_URLS=1`, and even then only public addresses are fetched (see [MCP setup](mcp_setup.md)).

### Which MCP tools exist?

`list_strategies`, `preview_chunks`, `evaluate_chunking`, and `recommend_config` are registered in `src/chunktuner/mcp/tools.py`. Any host that supports stdio MCP can run `chunk-tune-mcp`.

## Troubleshooting

See [Troubleshooting](troubleshooting.md).
