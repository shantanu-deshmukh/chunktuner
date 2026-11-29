# Python API

Use the **library** when you need custom ingestion, param grids, caching, or embedding wiring inside an application or test. Use the **CLI** for ad-hoc exploration; use **MCP** when an agent host should call tools.

---

## Ingestion

### `FileIngestor`

Load supported files from disk. Use a `root` when you want to restrict paths to a subtree.

```python
from pathlib import Path
from chunktuner import FileIngestor

fi = FileIngestor(root=Path("/safe/corpus"))
docs = fi.ingest_dir(Path("/safe/corpus/docs"))
single = fi.ingest_path(Path("/safe/corpus/readme.md"))  # list[Document]
```

`ingest_dir` walks with `glob="**/*"` by default and skips unknown extensions. Binary formats (PDF, DOCX, …) require optional dependencies (`chunktuner[docling]`).

### `URLIngestor`

Fetch a single HTTP(S) URL into one `Document` (`ingest_url`). The response's content type decides
the document type: HTML → `html` (scripts, styles, nav and footer stripped), `text/markdown` → `markdown`,
`text/plain` → `text`, `application/pdf` → `pdf` (converted with docling, `chunktuner[docling]`). Other
content types are refused.

```python
from chunktuner import URLIngestor

doc = URLIngestor().ingest_url("https://example.com/page.html")
```

Every fetch goes through an SSRF guard (`chunktuner.ingestion.url_guard`):

- the host is resolved with `getaddrinfo` (IPv4 and IPv6) and refused if **any** address is private,
  loopback, link-local, CGNAT, multicast, reserved or unspecified (IPv4-mapped, 6to4 and NAT64 IPv6
  addresses are unwrapped and checked too);
- the connection is pinned to the checked address (TLS still verifies the real hostname);
- redirects are followed manually and every hop is checked again (`max_redirects=5`);
- the body is capped (`max_bytes`, default 10 MB) and the whole fetch at `timeout` (30 s);
- proxy environment variables are ignored, and the `User-Agent` is `chunktuner/<version>`.

Refusals raise `URLGuardError` (a `ValueError`). Constructor options: `strip_patterns`, `max_bytes`,
`max_redirects`.

### `RepoIngestor`

Walk a local checkout for code, `.md` and `.txt` files (`ingest_repo`). It skips `node_modules`,
`__pycache__`, `.git`, `dist`, `build`, `.venv`, `venv`, `*.min.js` and files whose resolved path leaves the
root (symlinks). Code documents get a `language` from the extension; `strip_patterns` applies to prose only.

```python
from pathlib import Path
from chunktuner import RepoIngestor

docs = RepoIngestor().ingest_repo(Path("./my-repo"))
```

---

## Strategies and registries

- **`default_registry`** — strategies that imported successfully on this install (optional deps may be missing).
- **`build_full_registry(encoding="cl100k_base", *, llm_model=None, llm_api_base=None, llm_api_key=None)`** — rebuild with a specific tiktoken encoding; the `llm_*` settings configure the `agentic` strategy (a `model` in its params still wins; default `gpt-4o-mini`).

```python
from chunktuner import default_registry, build_full_registry

reg = build_full_registry("cl100k_base")
strategy = reg.get("fixed_tokens")
chunks = strategy.chunk(doc, cfg)
```

Custom implementations follow the `ChunkingStrategy` protocol in `chunktuner.models`; register them with `StrategyRegistry.register`.

---

## Evaluation

### `Evaluator`

Chunks documents with a strategy, embeds chunk and query texts, and computes `EvalMetrics`. Pass a `ScoreCalculator` when calling `evaluate` to fill `EvalResult.score`.

```python
from chunktuner import DummyEmbeddingFunction, Evaluator, ScoreCalculator
from chunktuner import trivial_dataset_for_docs

ev = Evaluator(DummyEmbeddingFunction(), top_k=5)
scorer = ScoreCalculator(use_case="rag_qa")
ds = trivial_dataset_for_docs(docs)
result = ev.evaluate(strategy, cfg, docs, ds, scorer=scorer)
```

Pass `enable_generation_metrics=True` to also compute RAGAS `faithfulness` / `answer_relevancy` (see [RAGAS](#ragas-ragasbridge) below).

`retrieval_mode` picks the first-stage ranking: `"dense"` (default, embedding cosine similarity), `"bm25"` (lexical BM25 over all corpus chunks with corpus-wide IDF; makes no embedding calls) or `"hybrid"` (dense and BM25 fused with reciprocal rank fusion, k = 60). `bm25` and `hybrid` need `chunktuner[bm25]`; BM25 lowercases, drops English stopwords, does not stem, and its default tokenizer drops 1-character words, so it is approximate for code and CJK text. An optional `reranker` (any object following the `Reranker` protocol in `chunktuner.models`) reorders the top `rerank_candidates` (default 20) first-stage chunks of each ranking with one `score` call per query; effective k is unchanged and token metrics use the reranked order. The defaults (dense, no reranker) leave scores unchanged.

```python
from chunktuner.eval.rerankers import reranker_from_spec

reranker = reranker_from_spec("local")  # or "dummy", "local:<hf-model-id>", a LiteLLM rerank model
ev = Evaluator(DummyEmbeddingFunction(), retrieval_mode="hybrid", reranker=reranker)
```

`reranker_from_spec` builds `DummyReranker` for `"dummy"`, `CrossEncoderReranker` for `"local"` (`cross-encoder/ms-marco-MiniLM-L6-v2`) or `"local:<hf-model-id>"` (needs `chunktuner[late]`; downloads the model on first use), and `LiteLLMReranker` for any other string (calls the provider's rerank API, which may cost money). `EvalMetrics.reranker_overflow_ratio` reports the share of chunks longer than the reranker's input window.

`embedding_mode` picks how dense chunk vectors are computed (dense and hybrid only): `"independent"` (default) embeds each chunk on its own with an `EmbeddingFunction`; `"contextualized"` embeds each chunk with its whole document and needs an embedding function following the `ContextualizedEmbeddingFunction` protocol in `chunktuner.models` (`embed_chunk_groups` and `embed_queries`). `"contextualized"` with `retrieval_mode="bm25"`, or with a non-contextualized embedding function, raises `ValueError`.

```python
from chunktuner.eval.embeddings import embedding_from_spec

embed = embedding_from_spec("local:<hf-model-id>", "contextualized")  # or None (dummy), a LiteLLM model
ev = Evaluator(embed, embedding_mode="contextualized")
```

`embedding_from_spec(model, mode)` builds, for `"independent"`: `DummyEmbeddingFunction` when `model` is unset, `SentenceTransformerEmbeddingFunction` for `"local:<hf-model-id>"` (plain encode, no prompt) and `LiteLLMEmbeddingFunction` otherwise. For `"contextualized"` it builds the classes in `chunktuner.eval.contextual_embeddings`: `DummyContextualizedEmbeddingFunction` when `model` is unset, `LateChunkingEmbeddingFunction` for `"local:<hf-model-id>"` and `LiteLLMContextualizedEmbeddingFunction` otherwise. `local:` models need `chunktuner[late]` and download the model on first use; a bare `"local"` or `"local:"` raises `ValueError`. `embedding_from_workspace(model)` is the independent-mode shortcut.

`LateChunkingEmbeddingFunction` embeds each document's tokens once, in windows of the model's `max_seq_length` minus its special tokens that overlap by min(256, window // 4) tokens (later windows drop their first overlap tokens), and mean-pools each chunk's tokens; the leading special token (CLS) goes to the first chunk and the trailing one (SEP) to the last. It needs a fast tokenizer and rejects models that add prompt or chat-template tokens. Long-context mean-pooling models suit it best; short windows (e.g. 256 tokens) give little benefit. `LiteLLMContextualizedEmbeddingFunction` sends each document's chunks as one nested list (`input_type` `document`, queries `query`), packing requests under 1000 inputs, 120K tokens and 16K chunks (Voyage's limits; constructor arguments); a document over `max_tokens_per_doc` (32K) raises `ValueError`. The CLI and MCP embedding cache stores contextualized vectors in the same SQLite cache (`CachedContextualizedEmbeddingFunction` in `chunktuner.cache.wrapped_embeddings`), keyed by model, document hash, all chunk spans of the document and the chunk's span; `chunk-tune cache clear --model` clears them too.

### `ScoreCalculator`

Wraps `EvalMetrics` with use-case weights from `chunktuner.config.score_profile_weights` unless you pass `custom_weights`.

---

## `AutoTuner`

Grid search over `(strategy, params)` jobs, then rank by score.

```python
from chunktuner import AutoTuner, default_registry, Evaluator, ScoreCalculator, DummyEmbeddingFunction

tuner = AutoTuner(
    strategies=default_registry,
    evaluator=Evaluator(DummyEmbeddingFunction()),
    scorer=ScoreCalculator(use_case="rag_qa"),
)
rec = tuner.recommend(
    docs,
    "rag_qa",
    strategies=["fixed_tokens", "recursive_character"],
    param_grid={"fixed_tokens": [{"max_tokens": 256, "overlap_tokens": 0}]},
    max_docs=50,
    parallel=True,
    max_workers=4,
    progress=lambda done, total, message: print(f"{done}/{total} {message}"),
)
```

`progress(done, total, message)` is an optional callback called once per finished config (baseline included); `message` is the strategy and its params. It never changes the results, and an exception it raises is logged and ignored.

With `strategies=None`, every strategy compatible with the content type runs except the explicit-only `late_chunking` and `agentic`. Pass `encoding_name=` (default `cl100k_base`) to match a non-default `tokenizer_encoding` when `parallel=True`. Parallel workers rebuild the evaluator with its `encoding_name`, `context_budget_tokens`, `batch_size`, `retrieval_mode`, `reranker`, `rerank_candidates` and `embedding_mode`; only the built-in rerankers (`DummyReranker`, `CrossEncoderReranker`, `LiteLLMReranker`) can be sent to them.

`parallel=True` uses a process pool; embedding payloads must be picklable, and on platforms that spawn workers (macOS, Windows) a script must call `recommend` under `if __name__ == "__main__":` (see the `AutoTuner` / parallel evaluation notes in the [API reference](api/tuner/auto_tuner.md)).

---

## Caching

`CachedEmbeddingFunction` delegates to an inner `EmbeddingFunction` and persists vectors through `EmbeddingCache`. Chunk text reuse can go through `ChunkCache` for advanced scenarios.

```python
from pathlib import Path
from chunktuner import CachedEmbeddingFunction
from chunktuner.cache.embedding_cache import EmbeddingCache, default_embedding_db_path
from chunktuner.eval.embeddings import LiteLLMEmbeddingFunction

cache_dir = Path.home() / ".cache" / "chunktuner"
db = default_embedding_db_path(cache_dir)
inner = LiteLLMEmbeddingFunction("text-embedding-3-small")
with EmbeddingCache(db, inner.model) as emb_cache:
    embed_fn = CachedEmbeddingFunction(inner, emb_cache)
    vecs = embed_fn.embed_documents(["hello", "world"])
```

---

## RAGAS (`RagasBridge`)

Install `chunktuner[ragas]` (RAGAS 0.4). `Evaluator(..., enable_generation_metrics=True)` answers each eval query with `llm_answer_model` (default `gpt-4o-mini`) from the retrieved chunks, then scores the answers with RAGAS `faithfulness` and `answer_relevancy`, using the same model as the judge through LiteLLM (any provider; `llm_api_base` / `llm_api_key` are passed through). `answer_relevancy` embeds with the evaluator's `embedding_fn` and is `None` (with a warning) for `DummyEmbeddingFunction`; `faithfulness` still runs. No provider API key is required up front, and neither metric needs `reference_answer`. Generation metrics are skipped for the placeholder (`trivial_dataset_for_docs`) dataset, and disabled with a warning when RAGAS is not installed. They are report-only: the default score weights do not include them. `llm_client` is unused (kept for compatibility).

```python
ev = Evaluator(
    embed,  # a real embedding function, for answer_relevancy
    enable_generation_metrics=True,
    llm_answer_model="<litellm-model>",
)
result = ev.evaluate(strategy, cfg, docs, dataset, scorer=scorer)
result.metrics.faithfulness, result.metrics.answer_relevancy
```

To call RAGAS directly, `RagasBridge(model, *, api_base=None, api_key=None, embedding_fn=None)` builds the judge, and `compute(questions, contexts, answers, query_ids=None)` returns `{"faithfulness": ..., "answer_relevancy": ...}` (means over queries; `None` when nothing could be scored). Pass `ragas_bridge=` to `Evaluator` to use your own bridge. chunktuner sets `RAGAS_DO_NOT_TRACK=true` (RAGAS telemetry off) unless you already set it. Use `estimate_generation_metrics(n_queries, n_configs, llm_model)` from `chunktuner.eval.cost_estimator` for the expected LLM calls, tokens and USD.

---

## Datasets

- **`trivial_dataset_for_docs`** — one synthetic query per document (no LLM), for smoke tests and defaults.
- **`DatasetBuilder`** — `build_from_user_file`, `build_from_docs`, and code-oriented helpers for richer `EvalDataset` instances.

See [Metrics](metrics.md) for field meanings on `EvalMetrics` / `EvalResult`.

---

## See also

- [API reference](api/index.md) — mkdocstrings module pages
- [Configuration](configuration.md)
- [Contributing](contributing.md) — changes upstream (strategies, tests, docs workflow)
