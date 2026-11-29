"""Tests for ``chunktuner.mcp.service`` helpers (no MCP transport)."""

from pathlib import Path

import pytest

from chunktuner.mcp import service
from chunktuner.mcp.service import (
    evaluate_chunking_impl,
    list_strategies_impl,
    preview_chunks_impl,
    recommend_config_impl,
)
from chunktuner.models import Document


def test_list_strategies_nonempty() -> None:
    rows = list_strategies_impl(None)
    names = {r["name"] for r in rows}
    assert "fixed_tokens" in names
    assert "recursive_character" in names


def test_preview_chunks_fixed_tokens() -> None:
    out = preview_chunks_impl(
        "alpha beta " * 30,
        "fixed_tokens",
        {"max_tokens": 24, "overlap_tokens": 0},
    )
    assert out and "start_offset" in out[0]


def test_path_must_be_under_base_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    f = corpus / "a.md"
    f.write_text("# Hi\n")
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(corpus))
    recommend_config_impl(str(f), "rag_qa", strategies=["fixed_tokens"], max_docs=1)

    outside = tmp_path / "outside.md"
    outside.write_text("x")
    with pytest.raises(ValueError):
        recommend_config_impl(str(outside), "rag_qa", strategies=["fixed_tokens"], max_docs=1)


def test_evaluate_chunking_rejects_unknown_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "c2"
    corpus.mkdir()
    (corpus / "a.txt").write_text("hello world " * 20)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(corpus))
    with pytest.raises(ValueError, match="Unknown strategy name"):
        evaluate_chunking_impl(
            str(corpus),
            "rag_qa",
            strategies=["not_a_real_strategy_name"],
            dry_run=True,
            max_docs=1,
        )


def test_evaluate_chunking_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "doc.txt").write_text("Sample content for cost estimate. " * 30)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(corpus))
    result = evaluate_chunking_impl(
        str(corpus),
        "rag_qa",
        strategies=["fixed_tokens"],
        dry_run=True,
        max_docs=2,
    )
    assert "total_tokens" in result
    assert "embedding_cost_usd" in result


# --- URL inputs (CHUNK_TUNER_ALLOW_URLS) and repo=True ---

_URL = "https://example.com/doc.md"
_URL_TEXT = "# Remote\n\n" + "Remote prose about chunking and retrieval. " * 40


def _fake_url_doc(self: object, url: str, *, timeout: float = 30.0) -> Document:
    return Document(id="url1", content=_URL_TEXT, content_type="markdown", source_url=url)


def _url_must_not_be_fetched(self: object, url: str, *, timeout: float = 30.0) -> Document:
    raise AssertionError("URLIngestor.ingest_url must not be called when URLs are disabled")


@pytest.mark.parametrize("gate", [None, "0", "true", "yes", " 1"])
def test_url_input_rejected_unless_gate_is_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: str | None
) -> None:
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    if gate is None:
        monkeypatch.delenv("CHUNK_TUNER_ALLOW_URLS", raising=False)
    else:
        monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", gate)
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _url_must_not_be_fetched)
    assert service.url_inputs_allowed() is False
    with pytest.raises(ValueError, match="URL inputs are disabled"):
        evaluate_chunking_impl(_URL, "rag_qa", dry_run=True)
    with pytest.raises(ValueError, match="URL inputs are disabled"):
        recommend_config_impl(_URL, "rag_qa", strategies=["fixed_tokens"])
    with pytest.raises(ValueError, match="URL inputs are disabled"):
        preview_chunks_impl(None, "fixed_tokens", {}, url=_URL)


def test_url_input_accepted_with_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _fake_url_doc)
    assert service.url_inputs_allowed() is True
    est = evaluate_chunking_impl(_URL, "rag_qa", strategies=["fixed_tokens"], dry_run=True)
    assert est["total_tokens"] > 0
    out = evaluate_chunking_impl(_URL, "rag_qa", strategies=["fixed_tokens"], max_docs=1)
    assert out["results"]
    rec = recommend_config_impl(_URL, "rag_qa", strategies=["fixed_tokens"], max_docs=1)
    assert rec["best"]["config"]["name"]
    with pytest.raises(ValueError, match="content_type='code'"):
        evaluate_chunking_impl(_URL, "rag_qa", content_type="code", dry_run=True)


def test_url_fetch_error_becomes_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.ingestion.url_guard import URLGuardError

    def _blocked(self: object, url: str, *, timeout: float = 30.0) -> Document:
        raise URLGuardError("Refusing blocked address")

    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _blocked)
    with pytest.raises(ValueError, match="Refusing blocked address"):
        evaluate_chunking_impl(_URL, "rag_qa", dry_run=True)


def test_url_with_dataset_path_outside_base_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "ds.json"
    outside.write_text("{}")
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _url_must_not_be_fetched)
    with pytest.raises(ValueError, match="CHUNK_TUNER_BASE_DIR"):
        evaluate_chunking_impl(_URL, "rag_qa", dataset_path=str(outside), dry_run=True)


def test_preview_chunks_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _fake_url_doc)
    out = preview_chunks_impl(None, "fixed_tokens", {"max_tokens": 32}, url=_URL)
    assert out
    assert all(_URL_TEXT[c["start_offset"] : c["end_offset"]] == c["text"] for c in out)
    with pytest.raises(ValueError, match="exactly one of text or url"):
        preview_chunks_impl("x", "fixed_tokens", {}, url=_URL)
    with pytest.raises(ValueError, match="exactly one of text or url"):
        preview_chunks_impl(None, "fixed_tokens", {})
    monkeypatch.setenv("CHUNKTUNER_MAX_PREVIEW_CHARS", "10")
    with pytest.raises(ValueError, match="exceeds limit of 10"):
        preview_chunks_impl(None, "fixed_tokens", {}, url=_URL)


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n" * 5
    )
    (repo / "README.md").write_text("# Repo\n\n" + "Project readme text. " * 30)
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "index.js").write_text("function vendor() { return 1; }\n")
    return repo


def test_repo_skips_vendor_and_stays_under_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    repo = _make_repo(base)
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 1\n")
    (repo / "src" / "leak.py").symlink_to(outside)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    docs, root, _skipped = service._ingest(repo, 50, repo=True)
    assert root == repo
    paths = {Path(d.path or "").name for d in docs}
    assert paths == {"app.py", "README.md"}
    for d in docs:
        Path(d.path or "").resolve().relative_to(base.resolve())
    out = evaluate_chunking_impl(
        str(repo), "code_assist", strategies=["code_window"], repo=True, max_docs=5
    )
    assert out["results"]
    rec = recommend_config_impl(
        str(repo), "code_assist", strategies=["code_window"], repo=True, max_docs=5
    )
    assert rec["best"]["config"]["name"] == "code_window"


def test_repo_rejects_outside_base_file_and_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    repo = _make_repo(base)
    other = _make_repo(tmp_path / "elsewhere")
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _url_must_not_be_fetched)
    with pytest.raises(ValueError, match="CHUNK_TUNER_BASE_DIR"):
        evaluate_chunking_impl(str(other), "code_assist", repo=True, dry_run=True)
    with pytest.raises(ValueError, match="repo takes a local directory"):
        evaluate_chunking_impl(str(repo / "README.md"), "code_assist", repo=True, dry_run=True)
    with pytest.raises(ValueError, match="repo takes a local directory"):
        recommend_config_impl(_URL, "code_assist", repo=True)
