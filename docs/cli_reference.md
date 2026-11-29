# CLI reference

All commands are provided by the `chunk-tune` Typer app. Global patterns:

- **`path`**: file or directory to ingest (must exist), or an http(s) URL (see [URL and repository inputs](#url-and-repository-inputs)).
- **`--config`**: optional path to `.autochunk.yaml` (see [Configuration](configuration.md)).
- **`--output-format`**: `table` (default), `json`, or `yaml` where supported.

---

## `chunk-tune init`

Create `.autochunk.yaml` in the **current working directory**. `embedding_model` is `null` by default — dummy embeddings are used (no API calls) until you set a model.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m`, `--model` | string | none | Embedding model id (LiteLLM). Any embedding provider: `text-embedding-3-small` (OpenAI), `gemini/gemini-embedding-001` (Google), `openai/<id>` for local servers, or `local:<hf-model-id>` for a local sentence-transformers model (needs the `late` extra). Omit to keep dummy embeddings. |

```bash
chunk-tune init
# or, to bake in an embedding model:
chunk-tune init -m gemini/gemini-embedding-001
```

```text
Wrote /path/to/cwd/.autochunk.yaml
```

Fails with exit code `1` if `.autochunk.yaml` already exists.

---

## URL and repository inputs

`analyze`, `estimate`, `evaluate`, `recommend`, `compare` and `preview` take an `http://` / `https://` URL in place of a path (`cache` takes no path). The URL is fetched once
through the SSRF guard: private, loopback, link-local and reserved addresses are refused on every
redirect hop, the response is capped at 10 MB and 30 seconds, and only HTML, plain text, markdown and
PDF are accepted. Errors exit with code 1. With `--repo` (every command above except `preview`), a local directory is walked as a code
repository instead of a document folder. Remote git URLs are not cloned.

```bash
chunk-tune estimate https://example.com/docs/guide.html
chunk-tune recommend ./my-repo --repo --strategies code_ast,code_window
```

---

## `chunk-tune analyze`

Structural scan using tiktoken and heuristics — **no embeddings, no external APIs**.

| Argument / flag | Type | Default | Description |
|-----------------|------|---------|-------------|
| `path` | string | (required) | File, directory or http(s) URL (one document: HTML, plain text, markdown, or PDF with the `docling` extra) |
| `--repo` | flag | off | Treat a local directory as a code repository: skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL (clone first) |
| `--content-type` | string | auto | Override detected type |
| `--output-format` | choice | `table` | `table`, `json`, or `yaml` |
| `--config` | path | none | Workspace YAML |

```bash
chunk-tune analyze ./README.md
```

```text
path: README.md
sample_path: README.md
content_type: markdown
token_count: 412
...
heuristic_starting_strategy: recursive_character (~1600 chars)
```

`heuristic_starting_strategy` is chosen from the sampled text: many Markdown headers → `markdown_semantic (when available)`; several fenced code blocks → `code_ast (when available)`; otherwise `recursive_character (~1600 chars)`.

For directories, the first `.md` / `.txt` file under the tree is sampled.

---

## `chunk-tune estimate`

Dry-run **token, cost, and wall-time** estimates using `CostEstimator` — no API calls. Documents whose content type a selected strategy does not support (e.g. code with the default text strategies) are skipped with a warning naming the strategies that support them; if none remain, the command exits 1. Token counts use the workspace `tokenizer_encoding`.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `path` | string | (required) | File, directory or http(s) URL (one document: HTML, plain text, markdown, or PDF with the `docling` extra) |
| `--repo` | flag | off | Treat a local directory as a code repository: skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL (clone first) |
| `--strategies` | string | `fixed_tokens,recursive_character` | Comma-separated strategy names |
| `--use-case` | string | `rag_qa` (or `use_case` in YAML) | Scoring profile (`rag_qa`, `search`, `summarization`, `code_assist`; any other value exits 2). Accepted for consistency with other commands; it does not change the estimate |
| `--max-docs` | int | `100` (or `max_docs` in YAML) | Cap documents after ingest and unsupported-type filtering |
| `--config` | path | none | `.autochunk.yaml` |
| `--output-format` | choice | `table` | `table`, `json`, or `yaml` |
| `--generate-dataset` | bool | false | Also estimate LLM eval-dataset generation (adds `llm_model` and `llm_dataset_tokens`; `llm_cost_usd` uses that model's pricing) |
| `--llm-model` | string | none | LLM to estimate for `--generate-dataset` and `--generation-metrics`; default is workspace `llm_model` |
| `--generation-metrics` / `--no-generation-metrics` | bool | off (or `generation_metrics` in YAML) | Also estimate generation metrics as run by `evaluate` / `compare` / `recommend --generation-metrics`: about 6 LLM calls per eval query per config (1 answer, 2 `faithfulness`, 3 `answer_relevancy`) with a 2000-token context, for the dataset-generation query budget. Adds `generation_model`, `generation_llm_calls`, `generation_tokens` and `generation_cost_usd`, and a note that `answer_relevancy` also embeds a few short texts per query (not counted) |
| `--retrieval-mode` | choice | `dense` (or `retrieval_mode` in YAML) | With `bm25`, embedding tokens, cost and wall time are reported as 0 and a note says no embedding calls are made |
| `--reranker` | string | none (or `reranker` in YAML) | With a LiteLLM rerank model, adds a note estimating rerank requests (about 1 per eval query per config); they are not priced |
| `--embedding-mode` | choice | `independent` (or `embedding_mode` in YAML) | With `contextualized`, adds a note that each document's chunks are embedded together. Exits 2 with `--retrieval-mode bm25` |

```bash
chunk-tune estimate ./docs --strategies fixed_tokens,recursive_character
```

```text
Total embedding tokens (est.): ...
Embedding cost (USD est.): ...
LLM dataset cost (USD est.): ...
Generation metrics LLM calls (est.): ...   # with --generation-metrics
Generation metrics tokens (est., <llm_model>): ...
Generation metrics cost (USD est.): ...
Wall time (min est.): ...
Strategy-config combinations: ...
```

---

## `chunk-tune evaluate`

Runs the evaluator for each strategy × default param grid. Uses **dummy embeddings** only when both `--embedding-model` is omitted **and** `embedding_model` in the workspace YAML (from `--config` or cwd `.autochunk.yaml`) is empty or unset; otherwise a `local:<hf-model-id>` model runs locally with sentence-transformers (no prompt), and any other model string uses LiteLLM and you are prompted unless `--yes`. Documents whose content type a selected strategy does not support (e.g. code with the default text strategies) are skipped with a warning naming the strategies that support them; if none remain, the command exits 1.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `path` | string | (required) | File, directory or http(s) URL (one document: HTML, plain text, markdown, or PDF with the `docling` extra) |
| `--repo` | flag | off | Treat a local directory as a code repository: skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL (clone first) |
| `--strategies` | string | `fixed_tokens,recursive_character` | Comma-separated names |
| `--use-case` | string | `rag_qa` (or `use_case` in YAML) | `rag_qa`, `search`, `summarization`, `code_assist`; any other value exits 2 |
| `--max-docs` | int | `20` (or `max_docs` in YAML) | Max documents |
| `--top-k` | int | `5` | No effect on metrics: retrieval depth is the effective k = 2000-token context budget / avg chunk tokens |
| `--config` | path | none | Workspace YAML |
| `--output-format` | choice | `table` | `table`, `json`, or `yaml` |
| `--embedding-model` | string | none | If set, overrides workspace `embedding_model`. `local:<hf-model-id>` runs a sentence-transformers model locally (needs the `late` extra, downloads the model on first use; no prompt, no `max_tokens_per_run` check); any other non-empty model uses LiteLLM (prompts unless `--yes`). A bare `local` or `local:` exits 2 |
| `--api-base` | string | none | OpenAI-compatible API base (overrides workspace / `CHUNKTUNER_API_BASE`) |
| `--api-key` | string | none | API key for embeddings/LLM (overrides workspace / `CHUNKTUNER_API_KEY`) |
| `--llm-model` | string | none | LiteLLM id for the `agentic` strategy, `--generate-dataset` and `--generation-metrics` (answers and RAGAS judge); default is workspace `llm_model` |
| `--yes` | bool | false | Skip confirmation for real embeddings, `--generate-dataset` and `--generation-metrics` |
| `--dataset` | path | none | JSON/YAML eval dataset (`queries`: `question`, `document_id`, `answer_spans`, optional `reference_answer`). `document_id` may be the file path relative to `path`, an absolute path, or the file name. Mutually exclusive with `--generate-dataset` |
| `--generate-dataset` | bool | false | Generate questions with the resolved `--llm-model`; prompts unless `--yes`; cached under `cache_dir/datasets/` and reused for the same documents, model and settings. Run `estimate --generate-dataset` first |
| `--retrieval-scope` | choice | `document` | `document` or `corpus`: which ranking feeds the score's rank metrics (`mrr`, `recall@1`) |
| `--retrieval-mode` | choice | `dense` (or `retrieval_mode` in YAML) | First-stage retrieval: `dense` (embeddings), `bm25` (lexical BM25, no embedding calls) or `hybrid` (dense and BM25 fused with reciprocal rank fusion, k = 60). `bm25` and `hybrid` need the `bm25` extra |
| `--reranker` | string | none (or `reranker` in YAML) | Optional second stage that reorders the top 20 first-stage chunks of each ranking per query (one rerank call per query; effective k unchanged; token metrics use the reranked order): `dummy` (free, lexical, for tests), `local` (`cross-encoder/ms-marco-MiniLM-L6-v2`) or `local:<hf-model-id>` (local cross-encoder; needs the `late` extra, downloads the model), or any other string as a LiteLLM rerank model, e.g. `cohere/rerank-english-v3.0` (paid; prompts unless `--yes`; credentials come from the provider's env vars, not `--api-base` / `--api-key`). Warns on stderr when chunks exceed the reranker's input window |
| `--embedding-mode` | choice | `independent` (or `embedding_mode` in YAML) | `independent` embeds each chunk on its own; `contextualized` embeds each chunk with its whole document: late chunking for `local:<hf-model-id>` models (needs the `late` extra), otherwise a contextualized LiteLLM model, e.g. `voyage/voyage-context-4`. With `--retrieval-mode bm25` the command exits 2. Missing `late` extra exits 1 |
| `--no-cache` | bool | false | Disable the SQLite embedding cache (`cache_dir/chunktuner_cache.sqlite`); dummy embeddings are never cached |
| `--generation-metrics` / `--no-generation-metrics` | bool | off (or `generation_metrics` in YAML) | Also compute RAGAS `faithfulness` and `answer_relevancy` (report-only: not in the default scores). The resolved `--llm-model` answers each query from the retrieved chunks and judges the answers through LiteLLM (any provider; `--api-base` / `--api-key` apply), about 6 LLM calls per query per config; prompts with the estimated cost unless `--yes`. `answer_relevancy` embeds with the run's embedding model and is `n/a` with dummy embeddings. Needs `--dataset` or `--generate-dataset` (skipped with a warning on the placeholder dataset; neither metric needs `reference_answer`). Missing `ragas` extra exits 1. Run `estimate --generation-metrics` first. Table output appends `faithfulness=` / `answer_relevancy=` to each line |

Without `--dataset` or `--generate-dataset`, a placeholder dataset is used (one query per document, whose answer is the first 200 characters) and a warning is printed on stderr.

```bash
chunk-tune evaluate ./samples --output-format json
chunk-tune evaluate ./samples --dataset questions.yaml --retrieval-scope corpus
chunk-tune evaluate ./samples --dataset questions.yaml --retrieval-mode hybrid --reranker local
chunk-tune evaluate ./samples --dataset questions.yaml --embedding-model local:<hf-model-id> --embedding-mode contextualized
chunk-tune evaluate ./samples --dataset questions.yaml --embedding-model local:<hf-model-id> --generation-metrics --llm-model <litellm-model>
```

```text
fixed_tokens {'max_tokens': 256, ...} score=0.1234 recall=0.100 iou=0.050
...
```

---

## `chunk-tune recommend`

Full **AutoTuner** grid over strategies and default (or filtered) param grids; prints best config. Embedding resolution matches `evaluate`: **`--embedding-model` else workspace `embedding_model`**; dummy only when the resolved value is empty. Documents whose content type a selected strategy does not support (e.g. code with the default text strategies) are skipped with a warning naming the strategies that support them; if none remain, the command exits 1.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `path` | string | (required) | File, directory or http(s) URL (one document: HTML, plain text, markdown, or PDF with the `docling` extra) |
| `--repo` | flag | off | Treat a local directory as a code repository: skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL (clone first) |
| `--strategies` | string | `fixed_tokens,recursive_character` | Comma-separated names |
| `--use-case` | string | `rag_qa` (or `use_case` in YAML) | Use case for scoring (same values as `evaluate`) |
| `--max-docs` | int | `20` (or `max_docs` in YAML) | Max documents |
| `--top-k` | int | `5` | No effect on metrics (see `evaluate`) |
| `--config` | path | none | Workspace YAML |
| `--output-format` | choice | `table` | `table`, `json`, or `yaml` |
| `--embedding-model` | string | none | Overrides workspace `embedding_model` (see `evaluate`) |
| `--api-base` | string | none | Same as `evaluate` |
| `--api-key` | string | none | Same as `evaluate` |
| `--llm-model` | string | none | Same as `evaluate` |
| `--yes` | bool | false | Skip paid-call confirmation |
| `--no-baseline` | bool | false | Skip the baseline run (`fixed_tokens` 512/0, or `code_window` 512/0 for code) |
| `--dataset`, `--generate-dataset`, `--retrieval-scope`, `--retrieval-mode`, `--reranker`, `--embedding-mode`, `--no-cache`, `--generation-metrics` | | | Same as `evaluate` |

With `--generation-metrics`, table output adds `Generation metrics (best): ...` and `(baseline)` lines; JSON / YAML include them in each result's `metrics`.

```bash
chunk-tune recommend ./samples --no-baseline
```

---

## `chunk-tune compare`

Side-by-side comparison using the **first** default param set per strategy. Rich table to stdout; optional Markdown report. Embedding resolution matches `evaluate`. Documents whose content type a selected strategy does not support (e.g. code with the default text strategies) are skipped with a warning naming the strategies that support them; if none remain, the command exits 1.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `path` | string | (required) | File, directory or http(s) URL (one document: HTML, plain text, markdown, or PDF with the `docling` extra) |
| `--repo` | flag | off | Treat a local directory as a code repository: skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL (clone first) |
| `--strategies` | string | **required** | Comma-separated names |
| `--use-case` | string | `rag_qa` (or `use_case` in YAML) | Use case (same values as `evaluate`) |
| `--max-docs` | int | `15` (or `max_docs` in YAML) | Max documents |
| `--top-k` | int | `5` | No effect on metrics (see `evaluate`) |
| `--config` | path | none | Workspace YAML |
| `--report` | path | none | Write Markdown comparison table |
| `--embedding-model` | string | none | Overrides workspace `embedding_model` (see `evaluate`) |
| `--api-base` | string | none | Same as `evaluate` |
| `--api-key` | string | none | Same as `evaluate` |
| `--llm-model` | string | none | Same as `evaluate` |
| `--yes` | bool | false | Skip confirmation |
| `--dataset`, `--generate-dataset`, `--retrieval-scope`, `--retrieval-mode`, `--reranker`, `--embedding-mode`, `--no-cache`, `--generation-metrics` | | | Same as `evaluate` |

With `--generation-metrics`, the table and the report add `faithfulness` and `answer_relevancy` columns.

```bash
chunk-tune compare ./samples --strategies fixed_tokens,recursive_character --report cmp.md
```

---

## `chunk-tune preview`

Chunk a **single** document from a file path or inline string — no embeddings.

| Argument / flag | Type | Default | Description |
|-----------------|------|---------|-------------|
| `target` | string | (required) | File path, http(s) URL, or raw text |
| `-s`, `--strategy` | string | **required** | Registered strategy name |
| `--params` | JSON string | `{}` | Strategy params, e.g. `'{"max_tokens":256}'` |
| `--output-format` | choice | `table` | `table`, `json`, or `yaml` |
| `--config` | path | none | Workspace YAML |

```bash
chunk-tune preview ./README.md -s recursive_character --params '{"chunk_size_chars":1200}'
```

```text
[0:1150] tok=280 '## Overview\n\n...'
```

---

## `chunk-tune cache`

SQLite-backed embedding and chunk caches. Subcommands:

### `chunk-tune cache stats`

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--config` | path | none | Workspace YAML (for `cache_dir`) |
| `--model` | string | *(unset)* | Only embedding rows cached for this model; without it, all rows. Rows written before 0.3 (no recorded model) are counted only without `--model` |

```bash
chunk-tune cache stats
```

```text
Database: /Users/you/.cache/chunktuner/chunktuner_cache.sqlite
Embeddings: ...
Chunks: ...
```

Before any embedding has been cached, it prints `No cache database on disk yet.` and exits 0.

### `chunk-tune cache clear`

Same flags as `stats`. Without `--model`, clears all embedding and chunk rows for the resolved database; with `--model`, clears only that model's embedding rows, including its `--embedding-mode contextualized` vectors (chunk rows and rows written before 0.3 are kept).

```bash
chunk-tune cache clear --model text-embedding-3-small
```

```text
Caches cleared.
```
