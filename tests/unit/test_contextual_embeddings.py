"""D12: contextualized embedding backends (no network, no model downloads)."""

import re
import sys
import types
from typing import Any

import numpy as np
import pytest
from tenacity import RetryError, stop_after_attempt, wait_none

from chunktuner.eval.contextual_embeddings import (
    DummyContextualizedEmbeddingFunction,
    LateChunkingEmbeddingFunction,
    LiteLLMContextualizedEmbeddingFunction,
)
from chunktuner.eval.embeddings import DummyEmbeddingFunction
from chunktuner.models import ContextualizedEmbeddingFunction

# -- Dummy -----------------------------------------------------------------------------------


def test_dummy_contextualized_is_deterministic_and_document_aware() -> None:
    fn = DummyContextualizedEmbeddingFunction()
    assert isinstance(fn, ContextualizedEmbeddingFunction)
    assert fn.profile_name == "dummy/test"
    doc_a = "shared text. alpha context"
    doc_b = "shared text. beta context"
    groups = [(doc_a, [(0, 12), (13, 26)]), (doc_b, [(0, 12)]), ("empty", [])]
    out1 = fn.embed_chunk_groups(groups)
    out2 = DummyContextualizedEmbeddingFunction().embed_chunk_groups(groups)
    assert out1 == out2
    assert [len(g) for g in out1] == [2, 1, 0]
    # Same chunk text ("shared text.") in two documents -> different vectors.
    assert out1[0][0] != out1[1][0]
    assert np.isclose(np.linalg.norm(out1[0][0]), 1.0)
    # Queries equal the independent dummy document vectors.
    assert fn.embed_queries(["q1", "q2"]) == DummyEmbeddingFunction().embed_documents(["q1", "q2"])


# -- Late chunking with a fake sentence_transformers module ---------------------------------

_DIM = 64
_CLS, _SEP = 60, 61
_WORD = re.compile(r"\S+")


def _vec(word: str) -> np.ndarray:
    v = np.zeros(_DIM)
    v[int(word[1:])] = 1.0  # words are "w<k>"
    return v


def _onehot(i: int) -> np.ndarray:
    v = np.zeros(_DIM)
    v[i] = 1.0
    return v


class FakeFastTokenizer:
    """Whitespace tokenizer with offsets; specials are [CLS] ... [SEP]."""

    def __init__(self, is_fast: bool = True) -> None:
        self.is_fast = is_fast

    def num_special_tokens_to_add(self) -> int:
        return 2

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list]:
        words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
        if add_special_tokens and truncation and max_length is not None:
            words = words[: max_length - 2]
        offsets = [(a, b) for _, a, b in words]
        ids = [int(w[1:]) for w, _, _ in words]
        mask = [0] * len(words)
        if add_special_tokens:
            offsets = [(0, 0), *offsets, (0, 0)]
            ids = [_CLS, *ids, _SEP]
            mask = [1, *mask, 1]
        out: dict[str, list] = {"input_ids": ids, "offset_mapping": offsets}
        if return_special_tokens_mask:
            out["special_tokens_mask"] = mask
        return out


class _FakeTensor:
    """Mimics a torch tensor's ``detach().float().cpu().numpy()`` chain."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _install_fake_st(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_seq_length: int | None = 64,
    is_fast: bool = True,
    extra_rows: int = 0,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    tok = FakeFastTokenizer(is_fast=is_fast)

    class FakeSentenceTransformer:
        def __init__(self, model_name_or_path: str, device: str | None = None) -> None:
            calls.append({"init": model_name_or_path, "device": device})
            self.tokenizer = tok
            self.max_seq_length = max_seq_length

        def _rows(self, text: str) -> np.ndarray:
            enc = tok(text, add_special_tokens=True, truncation=True, max_length=max_seq_length)
            rows = [_onehot(i) for i in enc["input_ids"]]
            rows += [np.zeros(_DIM)] * extra_rows
            return np.stack(rows)

        def encode(self, inputs: list[str], **kwargs: Any) -> Any:
            calls.append({"inputs": list(inputs), **kwargs})
            if kwargs.get("output_value") == "token_embeddings":
                return [_FakeTensor(self._rows(t)) for t in inputs]
            return np.stack([self._rows(t)[1:-1].mean(axis=0) for t in inputs])

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return calls


def _words_doc(n: int) -> tuple[str, list[tuple[int, int]]]:
    text = " ".join(f"w{i}" for i in range(n))
    return text, [(m.start(), m.end()) for m in _WORD.finditer(text)]


def _mean(*vs: np.ndarray) -> list[float]:
    return np.mean(np.stack(vs), axis=0).tolist()


def test_late_chunking_single_window_assigns_cls_and_sep(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_st(monkeypatch)
    fn = LateChunkingEmbeddingFunction("org/model", device="cpu", batch_size=4)
    assert isinstance(fn, ContextualizedEmbeddingFunction)
    assert fn.profile_name == "local:org/model"
    assert fn.window == 62 and fn.overlap_tokens == 15
    text, words = _words_doc(6)
    spans = [(words[0][0], words[2][1]), (words[3][0], words[5][1])]
    (vecs,) = fn.embed_chunk_groups([(text, spans)])
    w = [_vec(f"w{i}") for i in range(6)]
    assert np.allclose(vecs[0], _mean(w[0], w[1], w[2], _onehot(_CLS)))
    assert np.allclose(vecs[1], _mean(w[3], w[4], w[5], _onehot(_SEP)))
    enc = calls[-1]
    assert enc["inputs"] == [text]
    assert enc["output_value"] == "token_embeddings" and enc["prompt"] == ""
    assert enc["batch_size"] == 4 and enc["show_progress_bar"] is False


@pytest.mark.parametrize("overlap", [None, 2, 0])
def test_late_chunking_multi_window_keeps_each_token_once(
    monkeypatch: pytest.MonkeyPatch, overlap: int | None
) -> None:
    calls = _install_fake_st(monkeypatch, max_seq_length=8)  # window = 6 tokens
    fn = LateChunkingEmbeddingFunction("m", overlap_tokens=overlap)
    text, words = _words_doc(20)
    whole = [(0, len(text))]
    per_word = list(words)
    out = fn.embed_chunk_groups([(text, whole), (text, per_word)])
    expected_whole = _mean(*[_vec(f"w{i}") for i in range(20)], _onehot(_CLS), _onehot(_SEP))
    assert np.allclose(out[0][0], expected_whole)
    assert len(calls[-1]["inputs"]) > 2  # several windows per document
    for i, v in enumerate(out[1]):
        extra = [_onehot(_CLS)] if i == 0 else [_onehot(_SEP)] if i == 19 else []
        assert np.allclose(v, _mean(_vec(f"w{i}"), *extra))


def test_late_chunking_overlapping_spans_and_nearest_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_st(monkeypatch)
    fn = LateChunkingEmbeddingFunction("m")
    text = "w0 w1   w2 w3 w4"
    w = [_vec(f"w{i}") for i in range(5)]
    spans = [
        (0, 5),  # w0 w1 (first chunk: gets CLS)
        (3, 13),  # w1 .. w3 (overlaps the first)
        (6, 7),  # whitespace only -> nearest token (w1 ends at 5, w2 starts at 8)
        (11, 16),  # w3 w4 (last chunk: gets SEP)
    ]
    (vecs,) = fn.embed_chunk_groups([(text, spans)])
    assert np.allclose(vecs[0], _mean(w[0], w[1], _onehot(_CLS)))
    assert np.allclose(vecs[1], _mean(w[1], w[2], w[3]))
    assert np.allclose(vecs[2], w[1].tolist())
    assert np.allclose(vecs[3], _mean(w[3], w[4], _onehot(_SEP)))


def test_late_chunking_document_without_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch)
    fn = LateChunkingEmbeddingFunction("m")
    (vecs,) = fn.embed_chunk_groups([("   ", [(0, 3)])])
    assert np.allclose(vecs[0], _mean(_onehot(_CLS), _onehot(_SEP)))


def test_late_chunking_empty_groups_skip_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_st(monkeypatch)
    fn = LateChunkingEmbeddingFunction("m")
    assert fn.embed_chunk_groups([("w0 w1", []), ("w2", [])]) == [[], []]
    assert fn.embed_chunk_groups([]) == []
    assert all("inputs" not in c for c in calls)


def test_late_chunking_row_mismatch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch, extra_rows=1)
    fn = LateChunkingEmbeddingFunction("m")
    with pytest.raises(ValueError, match="not supported for contextualized mode"):
        fn.embed_chunk_groups([("w0 w1", [(0, 2)])])


def test_late_chunking_requires_fast_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch, is_fast=False)
    with pytest.raises(ValueError, match="fast tokenizer"):
        LateChunkingEmbeddingFunction("m")


def test_late_chunking_requires_max_seq_length(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch, max_seq_length=None)
    with pytest.raises(ValueError, match="max_seq_length"):
        LateChunkingEmbeddingFunction("m")


def test_late_chunking_rejects_bad_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_st(monkeypatch, max_seq_length=8)
    with pytest.raises(ValueError, match="overlap_tokens"):
        LateChunkingEmbeddingFunction("m", overlap_tokens=6)


def test_late_chunking_queries_use_empty_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_st(monkeypatch)
    fn = LateChunkingEmbeddingFunction("m")
    (q,) = fn.embed_queries(["w1 w3"])
    assert np.allclose(q, _mean(_vec("w1"), _vec("w3")))
    assert calls[-1]["prompt"] == "" and calls[-1]["convert_to_numpy"] is True
    assert "output_value" not in calls[-1]
    assert fn.embed_queries([]) == []


def test_late_chunking_missing_extra_names_late(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="'late' extra"):
        LateChunkingEmbeddingFunction("m")


# -- LiteLLM contextualized -------------------------------------------------------------------


class _FakeLiteLLM(types.ModuleType):
    def __init__(self, fail_times: int = 0, attr_access: bool = False) -> None:
        super().__init__("litellm")
        self.fail_times = fail_times
        self.attr_access = attr_access
        self.calls: list[dict[str, Any]] = []

    def embedding(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError("transient")
        data = []
        for i, chunks in enumerate(kwargs["input"]):
            inner = [
                {"index": j, "embedding": [float(len(c)), float(ord(c[0]))]}
                for j, c in enumerate(chunks)
            ]
            data.append({"index": i, "data": list(reversed(inner))})
        data.reverse()  # shuffled at both levels
        if self.attr_access:
            return types.SimpleNamespace(
                data=[types.SimpleNamespace(index=d["index"], data=d["data"]) for d in data]
            )
        return {"data": data}


def _vec_for(text: str) -> list[float]:
    return [float(len(text)), float(ord(text[0]))]


@pytest.mark.parametrize("attr_access", [False, True])
def test_litellm_contextualized_nested_input_and_index_mapping(
    monkeypatch: pytest.MonkeyPatch, attr_access: bool
) -> None:
    fake = _FakeLiteLLM(attr_access=attr_access)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    fn = LiteLLMContextualizedEmbeddingFunction("voyage/voyage-context-3", "http://x", "k")
    assert isinstance(fn, ContextualizedEmbeddingFunction)
    assert fn.profile_name == "voyage/voyage-context-3"
    doc1, doc2 = "alpha beta gamma", "delta epsilon"
    groups = [(doc1, [(0, 5), (6, 16)]), ("unused", []), (doc2, [(0, 13)])]
    out = fn.embed_chunk_groups(groups)
    assert out == [[_vec_for("alpha"), _vec_for("beta gamma")], [], [_vec_for(doc2)]]
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["input"] == [["alpha", "beta gamma"], [doc2]]
    assert call["input_type"] == "document" and call["model"] == "voyage/voyage-context-3"
    assert call["api_base"] == "http://x" and call["api_key"] == "k"

    qs = fn.embed_queries(["first q", "second q"])
    assert qs == [_vec_for("first q"), _vec_for("second q")]
    assert fake.calls[1]["input"] == [["first q"], ["second q"]]
    assert fake.calls[1]["input_type"] == "query"


def test_litellm_contextualized_empty_groups_make_no_call(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLiteLLM()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    fn = LiteLLMContextualizedEmbeddingFunction("m")
    assert fn.embed_chunk_groups([("x", [])]) == [[]]
    assert fn.embed_queries([]) == []
    assert fake.calls == []


@pytest.mark.parametrize(
    ("limits", "expected_requests"),
    [
        ({"max_inputs": 2}, 2),
        ({"max_tokens": 3}, 3),
        ({"max_chunks": 2}, 3),
        ({}, 1),
    ],
)
def test_litellm_contextualized_packs_requests_under_limits(
    monkeypatch: pytest.MonkeyPatch, limits: dict[str, int], expected_requests: int
) -> None:
    fake = _FakeLiteLLM()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    fn = LiteLLMContextualizedEmbeddingFunction("m", **limits)
    # Each document: two one-word chunks (2 tokens, 2 chunks).
    pairs = [("cat", "dog"), ("sun", "sky"), ("red", "box")]
    groups = [(f"{a} {b}", [(0, 3), (4, 7)]) for a, b in pairs]
    out = fn.embed_chunk_groups(groups)
    assert len(fake.calls) == expected_requests
    for (text, spans), vecs in zip(groups, out, strict=True):
        assert vecs == [_vec_for(text[a:b]) for a, b in spans]
    for call in fake.calls:
        assert len(call["input"]) <= limits.get("max_inputs", 1000)


def test_litellm_contextualized_oversize_document_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLiteLLM()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    fn = LiteLLMContextualizedEmbeddingFunction("m", max_tokens_per_doc=3)
    text = "one two three four five"
    with pytest.raises(ValueError, match="max_tokens_per_doc=3"):
        fn.embed_chunk_groups([(text, [(0, len(text))])])
    assert fake.calls == []


def test_litellm_contextualized_count_mismatch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLiteLLM()

    def short(**kwargs: Any) -> dict[str, Any]:
        return {"data": [{"index": 0, "data": [{"index": 0, "embedding": [1.0]}]}]}

    fake.embedding = short  # type: ignore[method-assign]
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(
        LiteLLMContextualizedEmbeddingFunction._embed_request.retry, "stop", stop_after_attempt(1)
    )
    fn = LiteLLMContextualizedEmbeddingFunction("m")
    with pytest.raises(RetryError) as info:
        fn.embed_chunk_groups([("ab cd", [(0, 2), (3, 5)])])
    exc = info.value.last_attempt.exception()
    assert isinstance(exc, ValueError) and "1 vectors for an input of 2 chunks" in str(exc)


def test_litellm_contextualized_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLiteLLM(fail_times=2)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(
        LiteLLMContextualizedEmbeddingFunction._embed_request.retry, "wait", wait_none()
    )
    fn = LiteLLMContextualizedEmbeddingFunction("m")
    assert fn.embed_chunk_groups([("ab", [(0, 2)])]) == [[_vec_for("ab")]]
    assert len(fake.calls) == 3
    assert "api_base" not in fake.calls[0] and "api_key" not in fake.calls[0]
