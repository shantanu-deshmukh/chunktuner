"""Walk a repository tree into per-file ``Document`` records."""

import uuid
from pathlib import Path

from chunktuner.ingestion.content_type import (
    CODE_EXTENSIONS,
    detect_content_type,
    language_for_path,
)
from chunktuner.ingestion.preprocessor import preprocess
from chunktuner.models import ContentType, Document

_BAD_PARTS = frozenset({"node_modules", "__pycache__", ".git", "dist", "build", ".venv", "venv"})

_PROSE_EXTENSIONS = frozenset({".md", ".txt"})
_REPO_EXTENSIONS = frozenset(CODE_EXTENSIONS) | _PROSE_EXTENSIONS


class RepoIngestor:
    """Walk a repository tree into code or prose `Document` records (skips vendor dirs).

    Skips ``node_modules``, ``__pycache__``, ``.git``, ``dist``, ``build``, ``.venv``, ``venv``,
    ``*.min.js`` and any file whose resolved path leaves ``root`` (symlink escape).
    ``strip_patterns`` (regexes) apply to prose files only; code is kept verbatim.
    """

    def __init__(self, *, strip_patterns: list[str] | None = None) -> None:
        self.strip_patterns = strip_patterns

    def _skip(self, path: Path, root: Path) -> bool:
        rel = path.relative_to(root)
        if _BAD_PARTS.intersection(rel.parts):
            return True
        if path.name.endswith(".min.js"):
            return True
        return False

    def ingest_repo(self, root: Path) -> list[Document]:
        """Recursively ingest supported extensions under ``root``."""
        root = root.resolve()
        docs: list[Document] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _REPO_EXTENSIONS:
                continue
            if self._skip(path, root):
                continue
            try:
                path.resolve().relative_to(root)
            except (OSError, ValueError):
                continue
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            detected = detect_content_type(path, raw)
            if detected in ("markdown", "text"):
                ct: ContentType = "markdown" if detected == "markdown" else "text"
                content = preprocess(raw, detected, strip_patterns=self.strip_patterns)
            else:
                ct = "code"
                content = raw
            lang = language_for_path(path)
            docs.append(
                Document(
                    id=str(uuid.uuid4()),
                    content=content,
                    content_type=ct,
                    path=str(path),
                    language=lang,
                    metadata={"repo_root": str(root), "rel_path": str(path.relative_to(root))},
                )
            )
        return docs
