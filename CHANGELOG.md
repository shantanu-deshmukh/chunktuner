# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.0] - 2026-11-29

### Breaking

- The MCP server moved to the MCP Python SDK v2: the `mcp` extra (and dev group) now needs
  `mcp[cli]>=2.3,<3` (was `>=1.27,<2`). The server is built on `MCPServer` and speaks protocol
  2026-07-28 as well as the earlier revisions. Tool names, input fields and defaults, resource
  URIs, prompt names, `CHUNK_TUNER_BASE_DIR` / `CHUNK_TUNER_ALLOW_URLS` handling, `warnings` and
  `isError` results are unchanged. Code in the same environment that imports
  `mcp.server.fastmcp` (SDK v1) must migrate or pin chunktuner below this release.
- MCP errors: caller errors (invalid arguments, paths outside `CHUNK_TUNER_BASE_DIR`, URL gate,
  `ValueError` / `RuntimeError` from the library) still return `isError` with the message. Any
  other unexpected exception now returns only `Error executing tool <name>` (SDK v2 hides its
  text); the traceback is logged to stderr.
- The `ragas` extra is now `ragas>=0.4.4,<0.5` and `datasets>=4.0.0` (was `ragas>=0.3.2,<0.4`,
  `datasets>=2.14.7`). Generation metrics use the RAGAS 0.4 metrics collections, judged by the
  configured LiteLLM model instead of a default OpenAI model. RAGAS still installs `openai`,
  `langchain`, `langchain-openai`, `instructor` and `scikit-network`; chunktuner does not use
  them for judging.
- `RagasBridge` is now `RagasBridge(model, *, api_base=None, api_key=None, embedding_fn=None)`
  and `compute(questions, contexts, answers, query_ids=None)` (no ground truths): generation
  metrics no longer use the answer-span text as a reference. `RagasBridge.is_configured()` is
  removed.
- The `rag_qa` default weights no longer include `faithfulness` (was 0.10): generation
  metrics are report-only. Default scores are unchanged (it was always `None`, scored as 0);
  library users who enabled generation metrics will see `rag_qa` scores change. Custom
  weights can still use `faithfulness` and `answer_relevancy`.
- `AutoTuner.recommend()` without an explicit strategy list no longer runs `agentic`
  (it calls an LLM); like `late_chunking`, it runs only when named. The CLI and MCP defaults
  are unchanged.
- `.autochunk.yaml` keys `use_case`, `max_docs`, `max_tokens_per_run`, `strip_patterns`,
  `tokenizer_encoding` and `log_level` are now applied (they were stored but ignored). A CLI
  flag still wins; a key missing from the file leaves the command default. Because
  `chunk-tune init` writes `max_docs: 100` and `max_tokens_per_run: 250000`, workspaces
  created by `init` now evaluate up to 100 documents (was 20, or 15 for `compare`) and stop
  when the estimated tokens exceed 250k unless `--yes` is given.
- `code_ast` no longer treats a code document with no language (or an unknown one) as Python;
  it falls back to `code_window`. Set `Document.language` (e.g. `"python"`) for documents
  built by hand.
- `.tsx` files now get `language="tsx"` (was `typescript`) so they are parsed with the TSX
  grammar.
- `URLIngestor`: `text/plain` responses become `text` documents (previously `markdown`);
  `metadata` gains `final_url`.
- `estimate` skips documents the selected strategies cannot chunk, with the same warning as
  `evaluate`, and exits 1 if none remain (it used to count them, or print a zero estimate).
- The `code` extra requires `tree-sitter>=0.25` (was `>=0.22`), `tree-sitter-python>=0.23`
  and `tree-sitter-javascript>=0.25` (both were unpinned).

### Added

- MCP tools return structured content (`structuredContent`) with a generic output schema next to
  the JSON text: the response object for `evaluate_chunking` / `recommend_config`, and
  `{"result": [...]}` for `list_strategies` / `preview_chunks`.
- MCP progress notifications: `evaluate_chunking` (non-dry runs) and `recommend_config` report
  `done/total` and the strategy params after each evaluated config when the client sends a
  progress token. Python: `AutoTuner.recommend(progress=...)` takes a
  `progress(done, total, message)` callback (serial and parallel runs; results unchanged).
  The MCP Tasks extension is not used yet: the Python SDK does not implement it.
- `chunktuner` console script: the same stdio MCP server as `chunk-tune-mcp`, named after the
  package so `uvx --with 'mcp[cli]>=2.3,<3' chunktuner` works. Both exit 1 with an install hint
  when `mcp` 2.x is missing.
- `chunktuner --help` / `chunk-tune-mcp --help` (or `-h`) print usage and exit 0 instead of
  starting the stdio server.
- MCP Registry metadata (`server.json`, `io.github.shantanu-deshmukh/chunktuner`, PyPI / `uvx`) and
  a uv-type `.mcpb` bundle (`packaging/mcpb/`, built with `scripts/build_mcpb.sh`).
  `scripts/release.sh` keeps their versions in sync (`scripts/sync_mcp_versions.py`).
- URL and repository inputs. `analyze`, `estimate`, `evaluate`, `compare`, `recommend` and
  `preview` accept an `http://` / `https://` URL (one document: HTML, plain text, markdown, or
  PDF with the `docling` extra). `--repo` (all but `preview`) walks a local directory with
  `RepoIngestor`, skipping `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`.
  Remote git URLs are not cloned. Without `--repo`, local file and directory handling is unchanged.
- MCP / HTTP API: `path` accepts an http(s) URL only when `CHUNK_TUNER_ALLOW_URLS=1`; otherwise
  it is rejected before any network access. New optional fields: `repo` (boolean) on
  `evaluate_chunking` / `recommend_config` treats `path` as a code repository under
  `CHUNK_TUNER_BASE_DIR`, and `url` on `preview_chunks` (`text` is now optional: pass exactly
  one of `text` / `url`).
- User datasets can reference a URL document by its URL in `document_id`.
- `paragraph_group` strategy: groups consecutive blank-line paragraphs
  (`paragraphs_per_chunk`, `overlap_paragraphs`) under a `max_tokens` cap; a paragraph over
  the cap is split into token windows. Default grid: 2/3/4 paragraphs × 0/1 overlap.
- `semantic` strategy: `min_tokens` now merges chunks smaller than that into a neighbour
  (default 0: off).
- `analyze` and `preview` accept `--config`.
- Retrieval pipeline options. `--retrieval-mode dense|bm25|hybrid` on `evaluate`, `compare`,
  `recommend` and `estimate` (`.autochunk.yaml`: `retrieval_mode`; MCP / HTTP:
  `retrieval_mode`; Python: `Evaluator(retrieval_mode=...)`). `bm25` ranks with BM25 over
  all corpus chunks and makes no embedding calls; `hybrid` fuses dense and BM25 rankings
  with reciprocal rank fusion (k = 60). The default `dense` leaves scores unchanged.
- Optional second-stage reranking: `--reranker` (`.autochunk.yaml`: `reranker`; MCP / HTTP:
  `reranker`; Python: `Evaluator(reranker=..., rerank_candidates=20)`) reorders the top 20
  first-stage chunks per query. Specs: `dummy`, `local` / `local:<hf-model-id>` (local
  cross-encoder, default `cross-encoder/ms-marco-MiniLM-L6-v2`) or a LiteLLM rerank model
  string. The CLI asks for confirmation before a LiteLLM (paid) reranker unless `--yes`.
  New `Reranker` protocol and `chunktuner.eval.rerankers` / `chunktuner.eval.lexical`
  modules.
- Optional extras `bm25` (`bm25s`) and `late` (`sentence-transformers`, which installs
  `torch`: the local reranker, local embeddings and late chunking); both are included in
  `all`.
- `EvalMetrics.retrieval_mode`, `reranker` and `reranker_overflow_ratio` (share of chunks
  longer than the reranker's input window); the CLI warns on stderr when the ratio is above 0.
- `estimate` notes that `bm25` makes no embedding calls (embedding tokens, cost and wall time
  0) and, for a LiteLLM reranker, estimates the rerank requests (not priced). With `bm25`
  the `max_tokens_per_run` check is skipped.
- Embedding mode: `--embedding-mode independent|contextualized` on `evaluate`, `compare`,
  `recommend` and `estimate` (`.autochunk.yaml`: `embedding_mode`; MCP / HTTP:
  `embedding_mode`; Python: `Evaluator(embedding_mode=...)`). `contextualized` embeds each
  chunk with its whole document: late chunking for `local:<hf-model-id>` models (document
  tokens embedded once in overlapping windows of the model's `max_seq_length`, chunk vector =
  mean of its tokens), otherwise a contextualized LiteLLM model such as
  `voyage/voyage-context-4` (nested-list input; requests packed under 1000 inputs / 120K
  tokens / 16K chunks, 32K tokens per document). `contextualized` with `retrieval_mode bm25`
  exits 2 (MCP: error; HTTP: 400). The default `independent` leaves scores unchanged.
- Local embeddings: `embedding_model` accepts `local:<hf-model-id>` (sentence-transformers,
  `late` extra) in both modes; `embedding_from_workspace`, the CLI and the MCP / HTTP tools
  run it locally instead of passing the string to LiteLLM. Local models skip the external-API
  confirmation and the `max_tokens_per_run` check, and `estimate` reports their cost as 0.
  `.autochunk.yaml` `embedding_model` is validated: a bare `local` or `local:` is rejected
  (exit 2).
- `chunk-tune init` also writes `retrieval_mode: dense`, `reranker: null` and
  `embedding_mode: independent`.
- Contextualized vectors are cached in the same SQLite embedding cache, keyed by model,
  document hash, all chunk spans and the chunk's span; `cache clear --model` covers them.
- `EvalMetrics.embedding_mode` (`independent` / `contextualized`; `None` for `bm25`).
- New `ContextualizedEmbeddingFunction` protocol, `embedding_from_spec(model, mode)`,
  `SentenceTransformerEmbeddingFunction` and the `chunktuner.eval.contextual_embeddings`
  module (`DummyContextualizedEmbeddingFunction`, `LateChunkingEmbeddingFunction`,
  `LiteLLMContextualizedEmbeddingFunction`). `estimate` adds a note in contextualized mode.
- Generation metrics on the CLI and MCP: `--generation-metrics/--no-generation-metrics` on
  `evaluate`, `compare` and `recommend` (`.autochunk.yaml`: `generation_metrics`, default
  `false`, not written by `init`; MCP `evaluate_chunking` / `recommend_config` and HTTP:
  `generation_metrics`; Python: `Evaluator(enable_generation_metrics=True)`). They compute
  RAGAS `faithfulness` and `answer_relevancy`: the configured `llm_model` answers each eval
  query from the retrieved chunks and judges the answers through LiteLLM (any provider,
  with `api_base` / `api_key`). `answer_relevancy` embeds with the run's embedding model and
  is `None` with dummy embeddings. Report-only: not part of the default scores. Tables show
  them only when they ran. Without the `ragas` extra the CLI exits 1 with an install hint
  (MCP: error; HTTP: 400).
- `estimate --generation-metrics` (or `generation_metrics: true`) estimates their LLM
  calls (about 6 per eval query per config), tokens and USD; `estimate
  --no-generation-metrics` overrides `generation_metrics: true` in the yaml. New
  `CostEstimate` fields `generation_model`, `generation_llm_calls`, `generation_tokens` and
  `generation_cost_usd` (also on the MCP `evaluate_chunking` dry run with
  `generation_metrics: true`). `evaluate`, `compare` and `recommend` ask for confirmation
  with that estimate unless `--yes`. New `estimate_generation_metrics()` in
  `chunktuner.eval.cost_estimator`.
- chunktuner sets `RAGAS_DO_NOT_TRACK=true` (RAGAS telemetry off) unless the variable is
  already set.
- `code_ast` parses JavaScript, TypeScript, TSX, Go, Java, Rust, C and C++ as well as Python,
  each by its own top-level definition node types (functions, classes, types, `impl` blocks,
  namespaces, ...). `merge_small` works the same for all of them. Python output is unchanged.
  An oversized class / interface / `impl` / `trait` / `mod` / namespace / struct is split one
  level deep at its members before the `code_window` fallback. Rust attributes stay with
  their item, and the `;` after a C/C++ struct stays with the struct. Other languages still
  fall back to `code_window`.
- The `code` extra adds the grammar wheels `tree-sitter-typescript`, `-go`, `-java`, `-rust`,
  `-c` and `-cpp` (`tree-sitter-javascript` was already listed).
- Ingestion collects `.jsx`, `.mjs`, `.cjs`, `.mts`, `.cts`, `.cc`, `.cxx`, `.hpp`, `.hh`,
  `.hxx` and `.h` files as code (`.h` is parsed as C++, whose grammar also handles C headers).
  `FileIngestor` now also collects `.tsx`.

### Changed

- `URLIngestor` SSRF guard rewritten (`chunktuner.ingestion.url_guard`): every address from
  `getaddrinfo` (IPv4 and IPv6) is checked, not only the first IPv4 one; the blocklist now covers
  `0.0.0.0/8`, `100.64.0.0/10`, `fe80::/10`, multicast, reserved, and IPv4-mapped / 6to4 / NAT64
  IPv6; the connection is pinned to the checked address (no DNS rebinding); redirects are
  followed manually with every hop re-checked (5 max); responses are capped at 10 MB and 30 s;
  only HTML, plain text, markdown and PDF are accepted; proxy environment variables are ignored;
  `User-Agent: chunktuner/<version>`. Refusals raise `URLGuardError` (a `ValueError`).
- `RepoIngestor` skips files whose resolved path leaves the repository root (symlinks) and
  takes `strip_patterns` (applied to prose files).
- One extension → language map (`chunktuner.ingestion.content_type.CODE_EXTENSIONS`,
  `language_for_path()`) is used by `FileIngestor`, `RepoIngestor` and
  `detect_content_type`.
- `AutoTuner.recommend()` without an explicit strategy list now also tries `paragraph_group`
  on text, Markdown and HTML, so its recommendation can change. The CLI and MCP defaults
  (`fixed_tokens`, `recursive_character`) are unchanged.
- `code_ast` now honours `merge_small` (set in its default grid): Python files are covered
  completely, including imports and module-level code, and small consecutive units are
  merged up to `max_tokens`. Tuner results for Python code change accordingly; configs
  without `merge_small` keep one chunk per top-level function/class.
- `evaluate`, `compare`, `recommend` and the MCP evaluation tools skip documents whose
  content type a selected strategy does not support, with a warning that names strategies
  that do (MCP: in `warnings`), instead of crashing on mixed folders.
- `cache stats --model` and `cache clear --model` now act only on that model's embeddings
  (the cache records the model for new rows; rows from earlier versions are only included
  without `--model`).
- An invalid `.autochunk.yaml` value now exits 2 with `Error: invalid <path>: <key>: <problem>`
  instead of a traceback.
- An unknown `--use-case` (flag or yaml `use_case`) now exits 2 with the valid choices instead
  of silently scoring with `rag_qa`. The MCP tools `evaluate_chunking` / `recommend_config`
  (`isError`) and the HTTP routes (400) reject it too; their input schemas are unchanged.
- `Evaluator(enable_generation_metrics=True)` is an explicit opt-in and no longer checks for
  provider API key environment variables.
- Generation metrics are skipped with a warning for the placeholder dataset (no prompt, no
  LLM calls; MCP: in `warnings`).
- Release workflow: `publish.yml` checks that the tag matches the `pyproject.toml` version,
  runs the test suite and smoke-tests the built wheel before publishing; the GitHub Release is
  created only after the PyPI publish succeeds. The sdist ships an explicit file list.
- `examples/financial_analysis` resolves again (Python >= 3.11, `chunktuner[ragas]`,
  `datasets>=4` allowed).

### Deprecated

- `Evaluator(llm_client=...)`: the parameter is accepted and stored but not used for anything
  (kept for compatibility).

### Removed

- `RagasBridge.is_configured()` (generation metrics no longer check for provider API key
  environment variables).

### Fixed

- `estimate`, the `max_tokens_per_run` check and parallel tuner workers ignored
  `tokenizer_encoding` and always counted with `cl100k_base`.
- Parallel tuner workers (`AutoTuner(parallel=True)`) built their evaluator
  with default settings: they counted tokens with `cl100k_base` even with `tokenizer_encoding:
  o200k_base`, and ignored the evaluator's `context_budget_tokens` and `batch_size`.
- `estimate` crashed on unknown strategy names; it now exits with an error message.
- `estimate` under-reported embedding cost 1000× for models priced in litellm's model table
  (for example, 0.0 instead of 0.0004 USD for the test fixtures).
- On installs without the `semantic` extra, `semantic` was still registered, so
  `AutoTuner.recommend()` without an explicit strategy list failed; it is now registered only
  when `semchunk` is importable.
- `fixed_tokens` (and `late_chunking`, `structural_semantic` and `paragraph_group`, which
  use it) crashed with "Token decode length mismatch" on text where a token splits a
  multibyte character, such as Japanese or emoji.
- `structural_semantic` crashed on DOCX and PPTX documents.
- `evaluate` and `recommend` crashed on unknown strategy names; they now exit with an error
  message. `compare` on a folder with no supported documents now says so.
- `cache stats` under-reported the cache size (vectors are stored as float64).
- `chunk-tune cache stats` / `cache clear` crashed with a traceback (exit 1) on an invalid
  `.autochunk.yaml`; like the other commands, they now exit 2 with the error message.
- `agentic` ignored the configured LLM: it always called `gpt-4o-mini` with no
  `api_base` / `api_key`, whatever `--llm-model`, `--api-base`, `--api-key`, yaml
  `llm_model` or `CHUNKTUNER_LLM_MODEL` said. It now uses them on `evaluate`, `compare`,
  `recommend`, parallel tuner workers and the MCP server; a `model` in the strategy's params
  still wins. New `build_full_registry(llm_model=, llm_api_base=, llm_api_key=)` and
  `AgenticStrategy(model=)`.
- `agentic` was missing from `default_registry` (and so from `preview`, `estimate` and the
  CLI's default registry) because of an import cycle between `chunktuner.config` and
  `chunktuner.eval`.
- On installs without the `semantic` extra, `markdown_semantic` was still registered and
  failed when it chunked; like `semantic`, it is now registered only when `semchunk` is
  importable.
- The documentation site's navigation left out the FAQ, Troubleshooting, Providers,
  Metrics glossary, Contributing and Integrations pages. The navigation and API pages are
  now built only by `scripts/gen_api_pages.py`.
- `evaluate --embedding-model` and `init --model` help said every model calls LiteLLM;
  `local:<hf-model-id>` runs locally.

## [0.2.1] - 2026-11-18

### Fixed

- `chunk-tune` crashed on start with typer >= 0.29 (`Option() got an unexpected keyword
  argument 'click_type'`), which is what a fresh install of 0.2.0 resolves to. The
  `--retrieval-scope` option now validates its value with a callback that works on every
  supported typer version.

## [0.2.0] - 2026-11-18

### Breaking

- Python 3.10 is no longer supported (end of life October 2026). Requires Python >= 3.11;
  tested on 3.11, 3.12, 3.13 and 3.14.
- `late_chunking` is no longer included when the tuner runs all strategies by default. It is
  a fixed-token fallback (true late chunking is not implemented) and runs only when named
  explicitly.

### Added

- `--dataset PATH` and `--generate-dataset` on `evaluate`, `compare` and `recommend` (and the
  matching optional MCP/API fields `dataset_path`, `generate_dataset`). Generated datasets
  show up in `estimate --generate-dataset`, ask for confirmation unless `--yes` is given, and
  are cached.
- Corpus-wide retrieval metrics (`corpus_recall_at_k`, `corpus_mrr`, `corpus_ndcg_at_k`)
  reported next to the existing per-document metrics, and `--retrieval-scope
  [document|corpus]` (MCP: `retrieval_scope`) to choose which set drives the score. The
  default stays `document`.
- Embedding cache is now used by `evaluate`, `compare`, `recommend` and the MCP evaluation
  tools when a real embedding model is configured; disable with `--no-cache` (MCP:
  `use_cache=false`).
- MCP responses include a `warnings` list; `preview_chunks` accepts `content_type`.
- `semantic` strategy: new `overlap_ratio` parameter.

### Changed

- Using the built-in placeholder eval dataset now prints a warning, and its source is
  reported as `trivial` (previously mislabelled `user_provided`).
- `semantic` strategy description now states it is token-budget recursive splitting via
  semchunk and does not use embeddings.
- README and docs describe what the CLI and MCP actually support (local files only; URL/repo
  ingestion and RAGAS metrics are available from the Python API only).
- Dependency bounds: `litellm>=1.83,<2` (excludes the compromised 1.82.7/1.82.8 releases),
  `mcp[cli]>=1.27,<2`, `ragas>=0.3.2,<0.4`; the `ragas` extra now declares `datasets`.

### Deprecated

- `semantic` parameter `similarity_threshold`; use `overlap_ratio` (same meaning).

### Fixed

- `recommend` on code files crashed because the fixed-token baseline does not support code;
  code now uses a `code_window` (512 tokens, no overlap) baseline.
- MCP `evaluate_chunking` ignored its `content_type` argument.
- RAGAS extra failed to import with recent `pyarrow` because of an old `datasets` version.
- Embedding cache stored vectors as float32, so warm-cache runs could differ slightly from
  uncached runs; vectors are now stored at full precision (old entries still load).

## [0.1.2] - 2026-05-11

## [0.1.0] - 2026-05-02

### Added

- Ten chunking strategies: `fixed_tokens`, `recursive_character`, `semantic`,
  `markdown_semantic`, `pdf_structural`, `structural_semantic`, `late_chunking`,
  `agentic`, `code_ast`, `code_window`
- Retrieval evaluation: token recall, IoU, precision, MRR, NDCG@k,
  duplication ratio, average chunk length
- Optional generation metrics via RAGAS: faithfulness, answer relevancy
- LLM-generated and user-provided evaluation datasets
- SQLite-backed embedding and chunk caches
- AutoTuner with optional parallel grid search (`ProcessPoolExecutor`)
- CLI: `init`, `analyze`, `estimate`, `evaluate`, `recommend`, `compare`, `preview`, `cache`
- Python MCP server (FastMCP, stdio): `list_strategies`, `preview_chunks`,
  `evaluate_chunking`, `recommend_config`
- Optional extras: `docling` (PDF/DOCX), `ragas`, `semantic`, `code`, `mcp`, `all`
