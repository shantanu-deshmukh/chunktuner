"""Content-type detection from path and optional text sample."""

import re
from pathlib import Path

# Code file extension -> language (the single source for every ingestor). Names match the
# code_ast grammars; ``.h`` is parsed as C++ (its grammar also handles plain C headers).
CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".h": "cpp",
}

_EXTENSION_MAP: dict[str, str] = {
    ".txt": "text",
    ".md": "markdown",
    ".mdx": "markdown",
    ".html": "html",
    ".htm": "html",
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    **dict.fromkeys(CODE_EXTENSIONS, "code"),
}


def language_for_path(path: Path) -> str | None:
    """Programming language for a code file extension, else ``None``."""
    return CODE_EXTENSIONS.get(path.suffix.lower())


def detect_content_type(path: Path, text_sample: str | None = None) -> str:
    """Map extension → type; optional markdown heuristic; fallback ``text``."""
    suf = path.suffix.lower()
    if suf in _EXTENSION_MAP:
        return _EXTENSION_MAP[suf]
    sample = text_sample if text_sample is not None else ""
    if not sample and path.is_file():
        try:
            sample = path.read_text(encoding="utf-8", errors="ignore")[:8000]
        except OSError:
            sample = ""
    if re.search(r"(?m)^#{1,3}\s+\S", sample):
        return "markdown"
    return "text"
