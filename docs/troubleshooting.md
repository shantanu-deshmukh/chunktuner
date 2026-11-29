# Troubleshooting

## `No module named …` for optional strategies or MCP

Install the matching optional extra (see `pyproject.toml` `[project.optional-dependencies]`):

| Import / error signal | Install |
|----------------------|---------|
| `semchunk` (semantic / markdown strategies) | `uv add "chunktuner[semantic]"` or `pip install 'chunktuner[semantic]'` |
| `docling` (PDF/DOCX/PPTX ingestion in `FileIngestor`) | `uv add "chunktuner[docling]"` |
| `generation metrics need RAGAS, which is not installed` with `--generation-metrics` (exit 1; MCP: error, HTTP: 400) | `uv add "chunktuner[ragas]"` |
| `tree_sitter` / grammar packages for `code_ast` | `uv add "chunktuner[code]"` |
| `mcp` when running `chunk-tune-mcp` | `uv add "chunktuner[mcp]"` or `uv sync --extra mcp` |
| `bm25s` when using `--retrieval-mode bm25` or `hybrid` | `uv add "chunktuner[bm25]"` |
| `sentence-transformers` when using `--reranker local` or `local:<hf-model-id>` | `uv add "chunktuner[late]"` |
| `Local embeddings need the optional 'late' extra` when using `--embedding-model local:<hf-model-id>` (exit 1) | `uv add "chunktuner[late]"` |

## Authentication errors (embeddings)

LiteLLM reads provider keys from standard environment variables (see [LiteLLM providers](https://docs.litellm.ai/docs/providers)). Examples: `OPENAI_API_KEY` for OpenAI. Pass `--embedding-model` on the CLI only when you intend to call a remote model, and confirm with `--yes` where the command requires it (`recommend`, `evaluate`, `compare`).

## `... is not supported for contextualized mode`

With `--embedding-mode contextualized`, a `local:<hf-model-id>` model is rejected when it has no fast tokenizer, reports no `max_seq_length`, or adds prompt or chat-template tokens (its token embeddings no longer line up with the document text). Use another sentence-transformers model, preferably a long-context mean-pooling one, or `--embedding-mode independent`. Any other model string is sent to LiteLLM as nested lists of chunks per document, so it must be a contextualized embedding model such as `voyage/voyage-context-4`; regular embedding models fail at the provider. `--embedding-mode contextualized` with `--retrieval-mode bm25` exits 2: use `dense` or `hybrid`.

## `faithfulness` / `answer_relevancy` are `n/a` or missing

Generation metrics run only with `--generation-metrics` (or `generation_metrics: true` in `.autochunk.yaml`) and a real dataset: with the placeholder dataset they are skipped with a warning (`--dataset FILE` or `--generate-dataset`). `answer_relevancy` embeds with the run's embedding model, so with dummy embeddings it is `n/a` (a warning says so) while `faithfulness` still runs. A query whose answer or judge LLM call fails is left out with a warning; when every query fails, the metric is `n/a`. Check that `--llm-model` (or `llm_model`) is a LiteLLM model id your credentials can call.

## MCP server not visible in your host

1. Run `uvx --from "chunktuner[mcp]" chunk-tune-mcp` (or `uv run chunk-tune-mcp` from a dev checkout with the `mcp` extra) and confirm it stays running without tracebacks.
2. Set `CHUNK_TUNER_BASE_DIR` to an **absolute** path to an existing directory that contains (or is a parent of) the files you pass to tools.
3. Restart the MCP host after editing its config.
4. MCP logging is configured on **stderr** in `chunktuner.mcp.server.run` at `INFO` by default — check the host’s server logs, not stdout (stdout is reserved for JSON-RPC).

## Path errors in MCP (`path must be under CHUNK_TUNER_BASE_DIR`)

`require_under_base` rejects paths that do not resolve under `CHUNK_TUNER_BASE_DIR`. Use paths inside that tree, and set the base to a **directory** that is an ancestor of your corpus files.

## URL errors (`URL inputs are disabled` / `SSRF guard`)

- `URL inputs are disabled; set CHUNK_TUNER_ALLOW_URLS=1`: MCP and the HTTP API reject http(s) inputs unless the server runs with `CHUNK_TUNER_ALLOW_URLS=1`. The CLI needs no flag.
- `SSRF guard: ... resolves to a private, loopback, link-local or reserved address`: the host (or a redirect target) resolves to a non-public address. This also applies to the CLI, so `localhost` or intranet docs servers cannot be fetched; save the page and pass the local file instead.
- `Unsupported content type`: only HTML, plain text, markdown and PDF responses are accepted. PDFs need the `docling` extra.
- `exceeds the ... byte limit` / `exceeded 30s`: responses are capped at 10 MB and 30 seconds. Download large files and pass the local path.

## Low retrieval metric scores

- Try different `max_tokens` / overlap settings on `fixed_tokens`, or other strategies (`chunk-tune analyze` suggests a starting heuristic).
- Inspect `avg_chunk_length` and duplication in the evaluation output — pathological splits can hurt recall.

## Offset invariant errors (`chunk.text` does not match `doc.content`)

Strategies must satisfy `doc.content[chunk.start_offset:chunk.end_offset] == chunk.text`. If you see a violation, file an issue with the strategy name, parameters, and document type. Offset tests live in `tests/unit/test_chunking_offsets.py`.
