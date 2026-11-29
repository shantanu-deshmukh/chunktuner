"""D14: one shared code extension → language map for every ingestor, and code_ast via the CLI."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chunktuner.cli import app
from chunktuner.ingestion.content_type import (
    CODE_EXTENSIONS,
    detect_content_type,
    language_for_path,
)
from chunktuner.ingestion.file_ingestor import FileIngestor
from chunktuner.ingestion.repo_ingestor import RepoIngestor
from tests._extras import require_extra

try:
    runner = CliRunner(mix_stderr=False)
except TypeError:
    runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI colours; Rich colours Typer's output when it detects CI."""
    return _ANSI.sub("", text)


EXPECTED = {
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
    ".h": "cpp",  # user decision: headers are parsed as C++ (also handles plain C)
}


def test_code_extension_map() -> None:
    assert CODE_EXTENSIONS == EXPECTED


@pytest.mark.parametrize("ext", sorted(EXPECTED))
def test_detect_and_language(ext: str) -> None:
    path = Path(f"src/file{ext}")
    assert detect_content_type(path, "") == "code"
    assert language_for_path(path) == EXPECTED[ext]
    assert language_for_path(Path(f"FILE{ext.upper()}")) == EXPECTED[ext]


def test_non_code_has_no_language() -> None:
    for name in ("a.md", "a.txt", "a.html", "a.pdf", "a.kt"):
        assert language_for_path(Path(name)) is None


def _write_tree(root: Path) -> None:
    for i, ext in enumerate(sorted(EXPECTED)):
        (root / f"f{i}{ext}").write_text(f"// file {i} héllo\n", encoding="utf-8")
    (root / "notes.md").write_text("# Notes\n\nprose\n", encoding="utf-8")
    (root / "skip.kt").write_text("fun main() {}\n", encoding="utf-8")


def test_file_ingestor_languages(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    docs = FileIngestor(root=tmp_path).ingest_dir(tmp_path)
    by_ext = {Path(d.path).suffix: d for d in docs}
    assert set(by_ext) == set(EXPECTED) | {".md"}  # .tsx included (was missing before D14)
    for ext, lang in EXPECTED.items():
        assert by_ext[ext].content_type == "code"
        assert by_ext[ext].language == lang
    assert by_ext[".md"].language is None


def test_repo_ingestor_languages(tmp_path: Path) -> None:
    _write_tree(tmp_path)
    docs = RepoIngestor().ingest_repo(tmp_path)
    by_ext = {Path(d.path).suffix: d for d in docs}
    assert set(by_ext) == set(EXPECTED) | {".md"}
    for ext, lang in EXPECTED.items():
        assert by_ext[ext].content_type == "code"
        assert by_ext[ext].language == lang


GO_SRC = (
    'package main\n\nimport "fmt"\n\n'
    "func a() int {\n\treturn 1\n}\n\n"
    "func b() int {\n\treturn 2 // héllo 🌍\n}\n\n"
    "func main() {\n\tfmt.Println(a() + b())\n}\n"
)
TS_SRC = (
    "interface P {\n  x: number;\n}\n\n"
    "export class K {\n  m(): number {\n    return 1;\n  }\n}\n\n"
    "function f(p: P): number {\n  return p.x; // 名前\n}\n"
)


@pytest.mark.parametrize(
    ("name", "module", "src", "starts"),
    [
        ("main.go", "tree_sitter_go", GO_SRC, ["func a()", "func b()", "func main()"]),
        (
            "mod.ts",
            "tree_sitter_typescript",
            TS_SRC,
            ["interface P", "export class K", "function f"],
        ),
    ],
)
def test_preview_code_ast(tmp_path: Path, name: str, module: str, src: str, starts: list[str]):
    """``preview -s code_ast`` on a .go/.ts file: one chunk per top-level definition."""
    require_extra("code", module)
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    params = json.dumps({"max_tokens": 512, "merge_small": False})
    args = ["preview", str(path), "-s", "code_ast", "--params", params]
    res = runner.invoke(app, [*args, "--output-format", "json"])
    assert res.exit_code == 0, _plain(res.stderr)
    rows = json.loads(res.stdout)
    assert len(rows) == len(starts)
    for row, start in zip(rows, starts, strict=True):
        assert src[row["start_offset"] :].startswith(start)
        assert row["preview"].startswith(start)
    table = runner.invoke(app, args)
    assert table.exit_code == 0, _plain(table.stderr)
    out = _plain(table.stdout)
    for start in starts:
        assert start in out
