# chunktuner MCP setup (Python / MCP SDK v2)

The MCP server is **pure Python**: it imports the `chunktuner` library directly (no Node.js, no separate HTTP hop for MCP).

It is built on the MCP Python SDK v2 (`mcp>=2.3,<3`, `MCPServer`). It speaks MCP protocol `2026-07-28` and still serves clients on the earlier revisions (`2024-11-05` to `2025-11-25`). The SDK v1 `FastMCP` server is gone. Upgrading chunktuner upgrades `mcp` to 2.x, and code that imports `mcp.server.fastmcp` in the same environment breaks (see the SDK [migration guide](https://py.sdk.modelcontextprotocol.io/v2/migration/)). The SDK's own HTTP client is `httpx2`, a separate module, so chunktuner's `httpx` (URL fetching) and LiteLLM are unaffected.

## Install

```bash
uv sync --extra mcp
# or
pip install 'chunktuner[mcp]'
```

## Claude Desktop (`claude_desktop_config.json`) / Claude Code (`.mcp.json`)

```json
{
  "mcpServers": {
    "chunktuner": {
      "command": "uvx",
      "args": ["--from", "chunktuner[mcp]", "chunk-tune-mcp"],
      "env": {
        "CHUNK_TUNER_BASE_DIR": "/absolute/path/to/your/corpus"
      }
    }
  }
}
```

- **`CHUNK_TUNER_BASE_DIR`**: every local `path` argument to tools must resolve under this directory (security boundary). Relative paths resolve against it. When it is unset, the base is the server's working directory.
- **`CHUNK_TUNER_ALLOW_URLS`**: set to `1` to let `evaluate_chunking` / `recommend_config` take an http(s) URL as `path` and `preview_chunks` take `url`. Unset (or any other value), URLs are rejected before any network access. Allowed fetches still go through the SSRF guard: every resolved address (IPv4 and IPv6) must be public, the connection is pinned to the checked address, every redirect hop is re-checked (5 max), the body is capped at 10 MB and 30 s, and only HTML, plain text, markdown and PDF (with the `docling` extra) are accepted. Only enable it when the agent may fetch arbitrary public URLs from the server's network.
- **`CHUNKTUNER_API_BASE`** / **`CHUNKTUNER_API_KEY`**: optional OpenAI-compatible endpoint and key for LiteLLM (LM Studio, Ollama, etc.). They apply to every LiteLLM call the server makes: embeddings when tools pass an `embedding_model`, and the `CHUNKTUNER_LLM_MODEL` calls (dataset generation, generation metrics, the `agentic` strategy). Do not put secrets in MCP tool arguments.
- **`CHUNKTUNER_LLM_MODEL`**: LiteLLM model id passed to the evaluator as `llm_answer_model` for MCP `evaluate_chunking` / `recommend_config` (dataset generation, generation metrics when enabled, etc.) and as the `agentic` strategy's model (also in `preview_chunks`); defaults to `gpt-4o-mini` when unset (see `chunktuner.config.DEFAULT_LLM_MODEL`). It applies regardless of whether an `embedding_model` is passed to the tool.
- **`CHUNKTUNER_MAX_PREVIEW_CHARS`**: maximum `text` length accepted by `preview_chunks` (default `500000` characters); longer input is rejected with an error suggesting `evaluate_chunking` with a file path.
- **`CHUNKTUNER_CACHE_DIR`**: used by the library helper `chunktuner.config.default_cache_dir`. MCP tools cache embeddings and generated datasets in the default workspace `cache_dir` (`~/.cache/chunktuner`), which is the same location `chunk-tune cache stats|clear` uses when no workspace config is given.
- **Entry point**: `chunk-tune-mcp` → `chunktuner.mcp.server:run` (stdio JSON-RPC on stdout; **never** `print()` in MCP code). The console script `chunktuner` is the same server, named after the package so that `uvx --with 'mcp[cli]>=2.3,<3' chunktuner` works (that is how the MCP Registry entry launches it). `chunk-tune-mcp --help` (or `chunktuner --help`) prints usage and the environment variables and exits 0; without `--help` the command starts the stdio server. Without `mcp` 2.x installed, both exit 1 with an install hint on stderr.

## MCP Registry and `.mcpb` bundle

- **MCP Registry:** the server is described by `server.json` at the repository root (name `io.github.shantanu-deshmukh/chunktuner`, PyPI package `chunktuner`, launched with `uvx`). The README carries the `mcp-name` line the registry uses to verify the PyPI package.
- **Desktop bundle:** `packaging/mcpb/` is a uv-type [MCP Bundle](https://github.com/modelcontextprotocol/mcpb) (manifest 0.4). It holds no code of its own; it installs `chunktuner[mcp]==<version>` from PyPI with uv.
  - When you install it, the host asks for the corpus folder (`CHUNK_TUNER_BASE_DIR`). It also offers optional settings: allow URLs (enter `1`), the LLM model, the API base and the API key.
  - To build it, run `scripts/build_mcpb.sh` (needs `npm install -g @anthropic-ai/mcpb`). The output is `dist/chunktuner-<version>.mcpb`.

## Cursor

Cursor’s MCP configuration uses the same **`command` / `args` / `env`** shape as above: register a server named (for example) `chunktuner` with `uvx`, args `["--from", "chunktuner[mcp]", "chunk-tune-mcp"]`, and set `CHUNK_TUNER_BASE_DIR` to an **absolute** corpus root. Where to paste this JSON depends on your Cursor version (global MCP settings vs project config); see the [Cursor MCP documentation](https://docs.cursor.com/context/model-context-protocol) for the current UI.

## Data handling

- **Embeddings:** When MCP tools are called with an `embedding_model`, `LiteLLMEmbeddingFunction` invokes your configured provider via LiteLLM (same as the CLI). An `embedding_model` of `local:<hf-model-id>` instead runs sentence-transformers on the server's machine (needs the `late` extra; the first call downloads the Hugging Face model; the dry run reports `embedding_cost_usd` 0). With no model, tools use `DummyEmbeddingFunction` — no external embedding calls (`src/chunktuner/mcp/service.py`).
- **Document content:** Ingestion reads files under the validated `path` inside `CHUNK_TUNER_BASE_DIR` or, with `CHUNK_TUNER_ALLOW_URLS=1`, fetches the given URL. The MCP server does not send document text to a chunktuner-operated cloud; stdout is reserved for the MCP JSON-RPC stream (`src/chunktuner/mcp/server.py`).
- **Logging:** Tool timing is logged at INFO to **stderr** in `chunktuner.mcp.tools` (no document body in those messages).
- **SQLite cache:** When a real `embedding_model` is used, `evaluate_chunking` / `recommend_config` cache embedding vectors in `~/.cache/chunktuner/chunktuner_cache.sqlite`. Pass `use_cache: false` to turn this off. Dummy embeddings are never cached. LLM-generated datasets (`generate_dataset: true`) are stored as JSON under `~/.cache/chunktuner/datasets/`. Use `chunk-tune cache stats|clear` to inspect or clear the embedding cache. See also [FAQ — caching](faq.md).

## Local dev (editable)

```bash
cd /path/to/chunktuner
uv run --extra mcp chunk-tune-mcp
```

## Optional HTTP API

The FastAPI app under `chunktuner.api` is separate from MCP. Start it with:

```bash
uv run uvicorn chunktuner.api.app:create_app --factory --host 127.0.0.1 --port 8765
```

Use this when you want REST clients; MCP hosts talk to `chunk-tune-mcp` only.

Routes mirror the MCP tools: `GET /health`, `GET /list_strategies`, `POST /preview_chunks`, `POST /evaluate_chunking` and `POST /recommend_config` (JSON bodies with the same fields as the tools). The same `CHUNK_TUNER_BASE_DIR` and `CHUNK_TUNER_ALLOW_URLS` rules apply. Set `CHUNK_TUNER_API_TOKEN` to require `Authorization: Bearer <token>` on every route except `GET /health`; unset, the API has no authentication, so keep it on `127.0.0.1`.

## Tools

| Tool | Purpose |
|------|---------|
| `list_strategies` | Strategies + param schemas |
| `preview_chunks` | Chunk inline `text`, or a fetched `url` when `CHUNK_TUNER_ALLOW_URLS=1` (no embeddings). Optional `content_type` (default `markdown`) |
| `evaluate_chunking` | Cost dry-run or full eval (dummy embeddings unless you pass a model + keys) |
| `recommend_config` | Full tuner + ranking |

### Optional fields on `evaluate_chunking` and `recommend_config`

| Field | Default | Description |
|-------|---------|-------------|
| `use_case` | `rag_qa` | Scoring profile: `rag_qa`, `search`, `summarization` or `code_assist` |
| `strategies` | `fixed_tokens`, `recursive_character` | Strategy names to run (see `list_strategies`). Unknown names are rejected with an error |
| `max_docs` | `20` | Maximum number of documents ingested from `path` |
| `dry_run` | `false` | `evaluate_chunking` only: return the cost estimate (`total_tokens`, `embedding_cost_usd`, `llm_cost_usd`, `estimated_wall_time_min`) without embedding or LLM calls |
| `embedding_model` | none | LiteLLM embedding model id, or `local:<hf-model-id>` for local sentence-transformers (needs the `late` extra). None uses dummy embeddings (no cost) |
| `repo` | `false` | Treat `path` (a directory under `CHUNK_TUNER_BASE_DIR`) as a code repository: walk it with `RepoIngestor`, which skips `node_modules`, `.git`, `dist`, `build`, virtualenvs and `*.min.js`. Not allowed with a URL |
| `content_type` | none | `evaluate_chunking` keeps only documents of this type and the strategies that support it. `recommend_config` uses it to select strategies |
| `top_k` | `5` | No effect on metrics. Retrieval depth is the effective k = 2000-token context budget / avg chunk tokens |
| `dataset_path` | none | JSON/YAML eval dataset file. It must resolve under `CHUNK_TUNER_BASE_DIR` or the call is rejected. `document_id` may be the file path relative to `path`, an absolute path, the file name, or the URL for a URL `path` |
| `generate_dataset` | `false` | Generate questions with `CHUNKTUNER_LLM_MODEL`. MCP has no confirmation prompt, so call `evaluate_chunking` with `dry_run: true, generate_dataset: true` first and check `llm_dataset_tokens` / `llm_cost_usd`. The result is cached and reused. Mutually exclusive with `dataset_path` |
| `retrieval_scope` | `document` | `document` or `corpus`: which ranking feeds the score's rank metrics |
| `retrieval_mode` | `dense` | First-stage retrieval: `dense` (embedding similarity), `bm25` (lexical BM25, no embedding calls) or `hybrid` (dense + BM25 fused with reciprocal rank fusion). `bm25` and `hybrid` need the `bm25` extra |
| `reranker` | none | Optional second-stage reranker spec: `dummy` (no cost), `local` or `local:<hf-model-id>` (local cross-encoder; needs the `late` extra, downloads the model), or any other string as a LiteLLM rerank model (e.g. `cohere/rerank-v3.5`; uses the provider's env vars and may cost money). MCP has no confirmation prompt, and the `evaluate_chunking` dry run does not count rerank calls. Invalid values are rejected, also on dry runs |
| `embedding_mode` | `independent` | How dense chunk vectors are computed: `independent` (each chunk embedded on its own) or `contextualized` (each chunk embedded with its whole document). With `contextualized`, an `embedding_model` of `local:<hf-model-id>` uses late chunking (needs the `late` extra and downloads the model); any other model must be a contextualized LiteLLM embedding model (e.g. `voyage/voyage-context-4`). `contextualized` with `retrieval_mode: bm25` is rejected with an error (HTTP: 400), also on dry runs |
| `use_cache` | `true` | SQLite embedding cache for real embedding models |
| `generation_metrics` | `false` | Also compute RAGAS `faithfulness` and `answer_relevancy` (report-only: not in the composite score). `CHUNKTUNER_LLM_MODEL` answers each eval query from the retrieved chunks and judges the answers through LiteLLM (about 6 LLM calls per query per config; may cost money). MCP has no confirmation prompt, so call `evaluate_chunking` with `dry_run: true, generation_metrics: true` first and check `generation_llm_calls` / `generation_cost_usd`. `answer_relevancy` needs a real `embedding_model` (`null` with dummy embeddings). Needs `dataset_path` or `generate_dataset`; with the placeholder dataset it is skipped and `warnings` says so. Without the `ragas` extra the call is rejected with an error (HTTP: 400) |

Responses (other than dry runs) include a `warnings` list. With neither `dataset_path` nor `generate_dataset`, a placeholder dataset is used (one query per document, whose answer is the first 200 characters), and `warnings` says so. Documents whose content type a selected strategy does not support are skipped and reported in `warnings` (also on `evaluate_chunking` dry runs); if none remain, the tool returns an error naming strategies that support them. `evaluate_chunking` also reports `dataset_summary.source` (`trivial`, `user_provided` or `llm_generated`).

## Results, errors and progress

- **Structured results:** every tool declares an output schema and returns `structuredContent`, as well as the same JSON as text content.
  - `evaluate_chunking` and `recommend_config` return the response object.
  - `list_strategies` and `preview_chunks` return `{"result": [...]}`, with one text block per list item.
  - The output schemas are generic objects, so new response fields never fail client-side validation.
- **Errors:** invalid arguments, a path outside `CHUNK_TUNER_BASE_DIR`, a URL while `CHUNK_TUNER_ALLOW_URLS` is not `1` and similar caller errors return a tool result with `isError: true` and the message (`Error executing tool <name>: <message>`). Unexpected internal errors return only `Error executing tool <name>`; the traceback is logged on the server's stderr.
- **Progress:** `evaluate_chunking` (not dry runs) and `recommend_config` send an MCP progress notification after each evaluated config.
  - `recommend_config` counts the baseline too, so a run of `fixed_tokens` alone reports 1/9 … 9/9.
  - The `message` is the strategy and its params.
  - Hosts only receive these when they send a progress token with the request. Results are the same either way.
- **Long runs / Tasks:** the 2026-07-28 spec moved Tasks (asynchronous tool calls) into the `io.modelcontextprotocol/tasks` extension. The MCP Python SDK does not implement it yet ([python-sdk#2806](https://github.com/modelcontextprotocol/python-sdk/issues/2806)), so `recommend_config` runs as a normal tool call and reports progress instead. Keep `max_docs` and `strategies` small if your host times out long calls.

## Resources & prompts

- Resources: `doc://overview`, `doc://strategy_guidelines`, `doc://metrics_guide`
- Prompts: `explain_chunking_results`, `design_eval_questions`

## See also

- [LangChain integration](integrations/langchain.md)
- [LlamaIndex integration](integrations/llamaindex.md)
- [Haystack integration](integrations/haystack.md)
- [LiteLLM embedding providers](https://docs.litellm.ai/docs/providers)
- [RAGAS documentation](https://docs.ragas.io/)
- [Docling documentation](https://ds4sd.github.io/docling/)
