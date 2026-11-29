"""Fetch remote URLs into ``Document`` objects (through the SSRF guard in ``url_guard``)."""

import os
import tempfile
import uuid
from pathlib import Path

import httpx

from chunktuner.ingestion.preprocessor import preprocess
from chunktuner.ingestion.url_guard import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_REDIRECTS,
    PDF_CONTENT_TYPE,
    FetchResult,
    Resolver,
    URLGuardError,
    fetch,
)
from chunktuner.models import ContentType, Document

__all__ = ["URLGuardError", "URLIngestor", "is_url"]


def is_url(target: str) -> bool:
    """True when ``target`` starts with ``http://`` or ``https://`` (case-insensitive)."""
    return target[:8].lower().startswith(("http://", "https://"))


class URLIngestor:
    """Fetch one HTTP(S) resource into a `Document`.

    HTML is preprocessed (scripts/styles/nav/footer stripped) as ``html``; ``text/markdown``
    becomes ``markdown``; ``text/plain`` becomes ``text``; PDF is converted with docling
    (``docling`` extra).
    Private, loopback, link-local and reserved destinations are refused on every redirect hop.
    """

    def __init__(
        self,
        *,
        strip_patterns: list[str] | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver | None = None,
    ) -> None:
        self.strip_patterns = strip_patterns
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self._transport = transport
        self._resolver = resolver

    def ingest_url(self, url: str, *, timeout: float = 30.0) -> Document:
        """GET ``url`` and map the response body to a `Document`."""
        res = fetch(
            url,
            max_bytes=self.max_bytes,
            timeout=timeout,
            max_redirects=self.max_redirects,
            transport=self._transport,
            resolver=self._resolver,
        )
        meta: dict = {"content_type_header": res.content_type, "final_url": res.final_url}
        if res.content_type == PDF_CONTENT_TYPE:
            content = self._pdf_to_markdown(res)
            content_type: ContentType = "pdf"
            meta["parser"] = "docling"
        else:
            raw = res.body.decode(res.charset or "utf-8", errors="replace")
            if res.content_type in ("text/html", "application/xhtml+xml"):
                content_type = "html"
            elif res.content_type in ("text/markdown", "text/x-markdown"):
                content_type = "markdown"
            else:
                content_type = "text"
            content = preprocess(raw, content_type, strip_patterns=self.strip_patterns)
        return Document(
            id=str(uuid.uuid4()),
            content=content,
            content_type=content_type,
            source_url=url,
            metadata=meta,
        )

    def _pdf_to_markdown(self, res: FetchResult) -> str:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as e:
            raise ImportError(
                "Install docling extra: uv sync --extra docling  (or pip install docling)"
            ) from e
        fd, name = tempfile.mkstemp(suffix=".pdf", prefix="chunktuner-url-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(res.body)
            md = DocumentConverter().convert(name).document.export_to_markdown()
        finally:
            Path(name).unlink(missing_ok=True)
        return preprocess(md, "markdown", strip_patterns=self.strip_patterns)
