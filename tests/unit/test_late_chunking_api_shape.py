"""D12: the installed sentence-transformers ``SentenceTransformer`` still has the API that
``LateChunkingEmbeddingFunction`` and ``SentenceTransformerEmbeddingFunction`` rely on.
Inspects the class only; no model is downloaded."""

import inspect

from tests._extras import require_extra

st = require_extra("late", "sentence_transformers")


def test_encode_accepts_late_chunking_keywords() -> None:
    params = inspect.signature(st.SentenceTransformer.encode).parameters
    for name in ("output_value", "prompt", "batch_size", "show_progress_bar", "convert_to_numpy"):
        assert name in params, name


def test_constructor_accepts_device_keyword() -> None:
    assert "device" in inspect.signature(st.SentenceTransformer.__init__).parameters


def test_tokenizer_and_max_seq_length_are_properties() -> None:
    assert isinstance(inspect.getattr_static(st.SentenceTransformer, "tokenizer"), property)
    assert isinstance(inspect.getattr_static(st.SentenceTransformer, "max_seq_length"), property)
