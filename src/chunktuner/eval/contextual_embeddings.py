"""Contextualized embedding backends: each chunk vector also sees its whole document.

- `DummyContextualizedEmbeddingFunction`: deterministic, for tests (no network).
- `LateChunkingEmbeddingFunction`: local late chunking with sentence-transformers (embed the
  document's tokens once, then mean-pool each chunk's tokens).
- `LiteLLMContextualizedEmbeddingFunction`: hosted contextualized-embedding APIs (e.g. Voyage
  ``voyage-context-4``) that take nested lists of chunks, via LiteLLM.

All implement `chunktuner.models.ContextualizedEmbeddingFunction`.
"""

from typing import Any

import numpy as np
import tiktoken
from tenacity import retry, stop_after_attempt, wait_exponential

from chunktuner.eval.embeddings import SENTENCE_TRANSFORMERS_MISSING, _hash_vec

_LOCAL_PREFIX = "local:"
_DEFAULT_MAX_OVERLAP = 256

ChunkGroups = list[tuple[str, list[tuple[int, int]]]]


class DummyContextualizedEmbeddingFunction:
    """Deterministic contextualized pseudo-embeddings for tests (no network).

    A chunk vector is ``normalize(hash(chunk text) + 0.5 * hash(document text))``, so the same
    chunk text in two documents gets different vectors. Query vectors equal the independent
    `DummyEmbeddingFunction` document vectors of the same text.
    """

    def __init__(self, profile_name: str = "dummy/test"):
        self.profile_name = profile_name

    def embed_chunk_groups(self, groups: ChunkGroups) -> list[list[list[float]]]:
        out: list[list[list[float]]] = []
        for text, spans in groups:
            if not spans:
                out.append([])
                continue
            doc_vec = np.asarray(_hash_vec(text, 2), dtype=np.float64)
            vecs: list[list[float]] = []
            for a, b in spans:
                v = np.asarray(_hash_vec(text[a:b], 0), dtype=np.float64) + 0.5 * doc_vec
                v = v / (float(np.linalg.norm(v)) + 1e-9)
                vecs.append(v.tolist())
            out.append(vecs)
        return out

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [_hash_vec(t, 0) for t in texts]


def _to_numpy(value: Any) -> np.ndarray:
    """Tensor (torch) or array-like → 2-D float64 numpy array."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


class LateChunkingEmbeddingFunction:
    """Local late chunking with a sentence-transformers model (downloads it on first use).

    Per document:

    1. Tokenize with offsets and no special tokens (a fast tokenizer is required).
    2. Split into macro windows of ``max_seq_length - num_special_tokens_to_add()`` tokens
       that overlap by ω = ``overlap_tokens`` or ``min(256, window // 4)`` tokens (ω is our
       choice; the late-chunking paper gives none).
    3. Encode the window substrings with ``output_value="token_embeddings"`` and ``prompt=""``.
    4. Re-tokenize each window to align rows with document char offsets; a row-count mismatch
       (e.g. a model that adds a prompt or chat template) raises ``ValueError``.
    5. Windows after the first drop their leading overlap tokens, so each token is kept once.
    6. Mean-pool the tokens whose char span overlaps each chunk. The first window's leading
       special tokens (CLS) go to the first chunk and the last window's trailing special
       tokens (SEP) to the last; a chunk overlapping no token takes its nearest token.

    A document within one window is a single encode with no truncation. Queries are encoded
    with ``prompt=""`` (pooled sentence embeddings). Prompt-based models (E5-style) therefore
    run without their prefixes; long-context mean-pooling models suit late chunking best.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        batch_size: int = 8,
        overlap_tokens: int | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(SENTENCE_TRANSFORMERS_MISSING) from exc
        self.model = model_id
        self.batch_size = batch_size
        self.profile_name = f"{_LOCAL_PREFIX}{model_id}"
        self._st: Any = SentenceTransformer(model_id, device=device)
        self._tokenizer: Any = self._st.tokenizer
        if not getattr(self._tokenizer, "is_fast", False):
            raise ValueError(
                f"Model {model_id!r} has no fast tokenizer (offset mapping is required); "
                "it is not supported for contextualized mode"
            )
        max_seq = self._st.max_seq_length
        if max_seq is None:
            raise ValueError(
                f"Model {model_id!r} reports no max_seq_length; it is not supported for "
                "contextualized mode"
            )
        self.max_seq_length = int(max_seq)
        self.window = self.max_seq_length - int(self._tokenizer.num_special_tokens_to_add())
        if self.window < 2:
            raise ValueError(
                f"Model {model_id!r} window ({self.window} tokens) is too short for "
                "contextualized mode"
            )
        overlap = (
            overlap_tokens
            if overlap_tokens is not None
            else min(_DEFAULT_MAX_OVERLAP, self.window // 4)
        )
        if not 0 <= overlap < self.window:
            raise ValueError(
                f"overlap_tokens must be >= 0 and < the window ({self.window}); got {overlap}"
            )
        self.overlap_tokens = overlap

    # -- windows ---------------------------------------------------------------------------

    def _windows(self, text: str) -> list[tuple[int, int, int]]:
        """``(char_start, char_end, dropped_tokens)`` per macro window of ``text``.

        A document without content tokens gets one window over the whole text whose rows
        (special tokens only) are pooled into every chunk.
        """
        enc = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        n = len(offsets)
        if n == 0:
            return [(0, len(text), -1)]
        out: list[tuple[int, int, int]] = []
        start = 0
        while True:
            end = min(start + self.window, n)
            dropped = 0 if not out else self.overlap_tokens
            out.append((offsets[start][0], offsets[end - 1][1], dropped))
            if end == n:
                return out
            start = end - self.overlap_tokens

    def embed_chunk_groups(self, groups: ChunkGroups) -> list[list[list[float]]]:
        plans: list[list[tuple[int, int, int]]] = []
        window_texts: list[str] = []
        for text, spans in groups:
            wins = self._windows(text) if spans else []
            plans.append(wins)
            window_texts.extend(text[a:b] for a, b, _ in wins)
        if not window_texts:
            return [[] for _ in groups]
        token_embs = self._st.encode(
            window_texts,
            output_value="token_embeddings",
            prompt="",
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        if len(token_embs) != len(window_texts):
            raise ValueError(
                f"Model {self.model!r} returned {len(token_embs)} outputs for "
                f"{len(window_texts)} windows; it is not supported for contextualized mode"
            )
        out: list[list[list[float]]] = []
        pos = 0
        for (text, spans), wins in zip(groups, plans, strict=True):
            if not spans:
                out.append([])
                continue
            embs = [_to_numpy(token_embs[pos + i]) for i in range(len(wins))]
            pos += len(wins)
            out.append(self._pool_document(text, spans, wins, embs))
        return out

    def _pool_document(
        self,
        text: str,
        spans: list[tuple[int, int]],
        wins: list[tuple[int, int, int]],
        embs: list[np.ndarray],
    ) -> list[list[float]]:
        # Kept content tokens: (doc char start, doc char end, vector).
        tokens: list[tuple[int, int, np.ndarray]] = []
        lead: list[np.ndarray] = []
        trail: list[np.ndarray] = []
        pooled_all: list[np.ndarray] = []
        kept_end = -1
        last = len(wins) - 1
        for w_idx, ((c0, c1, dropped), emb) in enumerate(zip(wins, embs, strict=True)):
            enc = self._tokenizer(
                text[c0:c1],
                add_special_tokens=True,
                return_offsets_mapping=True,
                return_special_tokens_mask=True,
                truncation=True,
                max_length=self.max_seq_length,
            )
            mask = list(enc["special_tokens_mask"])
            offs = list(enc["offset_mapping"])
            if emb.ndim != 2 or emb.shape[0] != len(mask):
                raise ValueError(
                    f"Model {self.model!r} produced {emb.shape[0] if emb.ndim else 0} token "
                    f"embeddings but its tokenizer gives {len(mask)} tokens (a prompt or chat "
                    "template?); it is not supported for contextualized mode"
                )
            if dropped < 0:  # no content tokens: pool every row into every chunk
                pooled_all.extend(emb[j] for j in range(emb.shape[0]))
                continue
            content = [j for j, m in enumerate(mask) if not m]
            first_c = content[0] if content else len(mask)
            last_c = content[-1] if content else -1
            window_end = kept_end
            for j, m in enumerate(mask):
                if m:
                    if w_idx == 0 and j < first_c:
                        lead.append(emb[j])
                    elif w_idx == last and j > last_c:
                        trail.append(emb[j])
                    continue
                a, b = c0 + int(offs[j][0]), c0 + int(offs[j][1])
                if w_idx > 0 and a < kept_end:
                    continue  # overlap region: already kept from the previous window
                tokens.append((a, b, emb[j]))
                window_end = max(window_end, b)
            kept_end = window_end

        if pooled_all:
            mean = np.mean(np.stack(pooled_all), axis=0)
            return [mean.tolist() for _ in spans]
        if not tokens:
            raise ValueError(
                f"Model {self.model!r} produced no content tokens for a non-empty document; "
                "it is not supported for contextualized mode"
            )

        order = sorted(range(len(spans)), key=lambda i: (spans[i][0], spans[i][1]))
        first_chunk, last_chunk = order[0], order[-1]
        # Vectorized span lookup: long documents can have many thousands of tokens and chunks.
        t_start = np.fromiter((t[0] for t in tokens), dtype=np.int64, count=len(tokens))
        t_end = np.fromiter((t[1] for t in tokens), dtype=np.int64, count=len(tokens))
        t_vecs = np.stack([t[2] for t in tokens])
        out: list[list[float]] = []
        for i, (a, b) in enumerate(spans):
            hit = np.flatnonzero((t_start < b) & (t_end > a))
            if hit.size == 0:
                dist = np.maximum(0, np.maximum(a - t_end, t_start - b))
                hit = np.array([int(np.argmin(dist))])
            vecs = [t_vecs[j] for j in hit]
            if i == first_chunk:
                vecs = vecs + lead
            if i == last_chunk:
                vecs = vecs + trail
            out.append(np.mean(np.stack(vecs), axis=0).tolist())
        return out

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        arr = self._st.encode(
            texts,
            prompt="",
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in np.asarray(arr, dtype=np.float64)]


def _field(obj: Any, key: str) -> Any:
    """``obj[key]`` for dict-like responses, else ``getattr(obj, key)``."""
    if isinstance(obj, dict):
        return obj[key]
    try:
        return obj[key]
    except (TypeError, KeyError, AttributeError):
        return getattr(obj, key)


class LiteLLMContextualizedEmbeddingFunction:
    """Hosted contextualized embeddings via LiteLLM (nested-list input, e.g. Voyage).

    Documents are packed into requests under ``max_inputs`` documents, ``max_tokens`` total
    chunk tokens and ``max_chunks`` chunks (tiktoken ``encoding_name`` counts). The defaults
    are Voyage's published limits; other providers can override them. A document over
    ``max_tokens_per_doc`` raises ``ValueError``. Input is always nested lists (never flat
    strings, which some LiteLLM versions auto-chunk).
    """

    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
        *,
        max_inputs: int = 1000,
        max_tokens: int = 120_000,
        max_chunks: int = 16_000,
        max_tokens_per_doc: int = 32_000,
        encoding_name: str = "cl100k_base",
    ):
        import litellm

        self._litellm = litellm
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.profile_name = model
        self.max_inputs = max_inputs
        self.max_tokens = max_tokens
        self.max_chunks = max_chunks
        self.max_tokens_per_doc = max_tokens_per_doc
        self._enc = tiktoken.get_encoding(encoding_name)

    def _provider_kwargs(self) -> dict[str, str]:
        kw: dict[str, str] = {}
        if self.api_base:
            kw["api_base"] = self.api_base
        if self.api_key:
            kw["api_key"] = self.api_key
        return kw

    def _count(self, text: str) -> int:
        return len(self._enc.encode_ordinary(text))

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=4, max=60))
    def _embed_request(self, inputs: list[list[str]], input_type: str) -> list[list[list[float]]]:
        resp = self._litellm.embedding(
            model=self.model, input=inputs, input_type=input_type, **self._provider_kwargs()
        )
        outer = sorted(_field(resp, "data"), key=lambda d: int(_field(d, "index")))
        if len(outer) != len(inputs):
            raise ValueError(
                f"Embedding model {self.model!r} returned {len(outer)} results for "
                f"{len(inputs)} inputs"
            )
        out: list[list[list[float]]] = []
        for item, chunks in zip(outer, inputs, strict=True):
            inner = sorted(_field(item, "data"), key=lambda d: int(_field(d, "index")))
            if len(inner) != len(chunks):
                raise ValueError(
                    f"Embedding model {self.model!r} returned {len(inner)} vectors for an "
                    f"input of {len(chunks)} chunks"
                )
            out.append([[float(x) for x in _field(e, "embedding")] for e in inner])
        return out

    def _pack(self, sizes: list[tuple[int, int, int]]) -> list[list[int]]:
        """Group ``(index, tokens, chunks)`` items into requests under the limits."""
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_tokens = cur_chunks = 0
        for idx, toks, n_chunks in sizes:
            if cur and (
                len(cur) + 1 > self.max_inputs
                or cur_tokens + toks > self.max_tokens
                or cur_chunks + n_chunks > self.max_chunks
            ):
                batches.append(cur)
                cur, cur_tokens, cur_chunks = [], 0, 0
            cur.append(idx)
            cur_tokens += toks
            cur_chunks += n_chunks
        if cur:
            batches.append(cur)
        return batches

    def embed_chunk_groups(self, groups: ChunkGroups) -> list[list[list[float]]]:
        out: list[list[list[float]]] = [[] for _ in groups]
        texts: dict[int, list[str]] = {}
        sizes: list[tuple[int, int, int]] = []
        for gi, (text, spans) in enumerate(groups):
            if not spans:
                continue
            chunks = [text[a:b] for a, b in spans]
            toks = sum(self._count(c) for c in chunks)
            if toks > self.max_tokens_per_doc:
                raise ValueError(
                    f"A document has {toks} chunk tokens, over max_tokens_per_doc="
                    f"{self.max_tokens_per_doc} for contextualized embedding model "
                    f"{self.model!r}; use fewer or shorter documents"
                )
            if len(chunks) > self.max_chunks:
                raise ValueError(
                    f"A document has {len(chunks)} chunks, over max_chunks={self.max_chunks} "
                    f"for contextualized embedding model {self.model!r}"
                )
            texts[gi] = chunks
            sizes.append((gi, toks, len(chunks)))
        for batch in self._pack(sizes):
            vecs = self._embed_request([texts[gi] for gi in batch], "document")
            for gi, v in zip(batch, vecs, strict=True):
                out[gi] = v
        return out

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = [[] for _ in texts]
        sizes = [(i, self._count(t), 1) for i, t in enumerate(texts)]
        for batch in self._pack(sizes):
            vecs = self._embed_request([[texts[i]] for i in batch], "query")
            for i, v in zip(batch, vecs, strict=True):
                out[i] = v[0]
        return out
