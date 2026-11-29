"""URL ingestor SSRF guard."""

import pytest

from chunktuner.ingestion.url_ingestor import URLIngestor


def test_url_ingestor_rejects_loopback() -> None:
    with pytest.raises(ValueError, match="SSRF guard"):
        URLIngestor().ingest_url("http://127.0.0.1/secret")


def test_url_ingestor_rejects_metadata_url() -> None:
    with pytest.raises(ValueError, match="SSRF guard"):
        URLIngestor().ingest_url("http://169.254.169.254/latest/meta-data/")


# --- content mapping (no network: MockTransport + public resolver stub) ---

import socket  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import httpx  # noqa: E402

from chunktuner.ingestion.url_ingestor import is_url  # noqa: E402


def _public_resolver(host, port, *a):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _ingestor(ctype: str, body: bytes) -> URLIngestor:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": ctype}, content=body)

    return URLIngestor(transport=httpx.MockTransport(handler), resolver=_public_resolver)


@pytest.mark.parametrize(
    ("ctype", "body", "expected_ct", "expected"),
    [
        (
            "text/html; charset=utf-8",
            b"<html><script>x()</script><p>Hello</p></html>",
            "html",
            "<html><p>Hello</p></html>",
        ),
        ("text/markdown", b"# Title\n\nBody\r\n", "markdown", "# Title\n\nBody"),
        ("text/plain; charset=latin-1", "caf\xe9".encode("latin-1"), "text", "caf\xe9"),
    ],
)
def test_url_content_mapping(ctype, body, expected_ct, expected) -> None:
    doc = _ingestor(ctype, body).ingest_url("https://docs.example/p")
    assert doc.content_type == expected_ct
    assert doc.content == expected
    assert doc.source_url == "https://docs.example/p"
    assert doc.path is None
    assert doc.metadata["final_url"] == "https://docs.example/p"


def test_url_pdf_via_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    class FakeConverter:
        def convert(self, name):
            from pathlib import Path

            seen["name"] = name
            seen["bytes"] = Path(name).read_bytes()
            doc = types.SimpleNamespace(export_to_markdown=lambda: "# Paper\n\ntext")
            return types.SimpleNamespace(document=doc)

    mod = types.ModuleType("docling.document_converter")
    mod.DocumentConverter = FakeConverter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docling", types.ModuleType("docling"))
    monkeypatch.setitem(sys.modules, "docling.document_converter", mod)
    doc = _ingestor("application/pdf", b"%PDF-1.7 fake").ingest_url("https://docs.example/a.pdf")
    from pathlib import Path

    assert doc.content_type == "pdf" and doc.content == "# Paper\n\ntext"
    assert seen["bytes"] == b"%PDF-1.7 fake"
    assert not Path(seen["name"]).exists()


def test_url_pdf_without_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    with pytest.raises(ImportError, match="docling"):
        _ingestor("application/pdf", b"%PDF").ingest_url("https://docs.example/a.pdf")


def test_is_url() -> None:
    assert is_url("https://x.example") and is_url("HTTP://x.example/a")
    assert not is_url("docs/a.md") and not is_url("ftp://x") and not is_url("httpx.md")
