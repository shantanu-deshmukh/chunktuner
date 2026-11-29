"""D14: code_ast for JavaScript, TypeScript/TSX, Go, Java, Rust, C and C++.

Each language case lists a header (imports / module code), the top-level definitions in order,
and a "big" function that exceeds the small cap so it must split into code_window pieces. Strings
and identifiers include multibyte text (accents, CJK, emoji) to exercise byte→char offsets.
"""

from dataclasses import dataclass

import pytest
import tiktoken

from chunktuner.chunking.code_ast import CodeASTStrategy, normalize_language
from chunktuner.models import Chunk, ChunkConfig, Document
from tests._extras import require_extra

ENC = tiktoken.get_encoding("cl100k_base")
SMALL_CAP = 96
BIG_LINES = 60


@dataclass(frozen=True)
class Case:
    language: str
    module: str
    header: str
    definitions: tuple[str, ...]
    big: str  # one oversized definition (contains BIG_LINES repeated body lines)


def _body(line: str) -> str:
    return "".join(f"    {line.format(i=i)}\n" for i in range(BIG_LINES))


CASES: dict[str, Case] = {
    "javascript": Case(
        "javascript",
        "tree_sitter_javascript",
        'import fs from "fs";\nconst 名前 = "héllo 🌍";',
        (
            "function small1(a) {\n  return a + 1;\n}",
            "export function small2(b) {\n  return b * 2;\n}",
            "class Greeter {\n  greet() {\n    return 名前;\n  }\n}",
        ),
        "function big(x) {\n" + _body('x = x + {i}; // ünïcode 🙂 "{i}"') + "  return x;\n}",
    ),
    "typescript": Case(
        "typescript",
        "tree_sitter_typescript",
        'import { readFileSync } from "fs";\nconst 名前: string = "héllo 🌍";',
        (
            "interface Point {\n  x: number;\n  y: number;\n}",
            "type Id = string;",
            "enum Color {\n  Red,\n  Green,\n}",
            "export class Greeter {\n  greet(): string {\n    return 名前;\n  }\n}",
            "namespace Util {\n  export const one = 1;\n}",
            "function add(a: number, b: number): number {\n  return a + b;\n}",
        ),
        "function big(x: number): number {\n"
        + _body('x = x + {i}; // ünïcode 🙂 "{i}"')
        + "  return x;\n}",
    ),
    "tsx": Case(
        "tsx",
        "tree_sitter_typescript",
        'import React from "react";\nconst 名前 = "héllo 🌍";',
        (
            "function Hello(): JSX.Element {\n  return <div>{名前}</div>;\n}",
            "interface Props {\n  label: string;\n}",
            "export function Label(p: Props) {\n  return <span>{p.label}</span>;\n}",
        ),
        "function Big() {\n"
        + _body('const v{i} = <b key="{i}">ünïcode 🙂</b>;')
        + "  return null;\n}",
    ),
    "go": Case(
        "go",
        "tree_sitter_go",
        'package main\n\nimport "fmt"\n\nvar 名前 = "héllo 🌍"',
        (
            "type Point struct {\n\tX int\n\tY int\n}",
            "func (p Point) Sum() int {\n\treturn p.X + p.Y\n}",
            "func main() {\n\tfmt.Println(名前)\n}",
        ),
        "func big(x int) int {\n" + _body('x = x + {i} // ünïcode 🙂 "{i}"') + "\treturn x\n}",
    ),
    "java": Case(
        "java",
        "tree_sitter_java",
        "package demo;\n\nimport java.util.List;",
        (
            "interface Named {\n    String 名前();\n}",
            "enum Color {\n    RED,\n    GREEN;\n}",
            "record Point(int x, int y) {\n"
            '    String label() {\n        return "héllo 🌍";\n    }\n}',
        ),
        "class Big {\n    int run(int x) {\n"
        + _body('x = x + {i}; // ünïcode 🙂 "{i}"')
        + "        return x;\n    }\n}",
    ),
    "rust": Case(
        "rust",
        "tree_sitter_rust",
        "use std::fmt;\n\nuse std::collections::HashMap; // 名前 héllo 🌍",
        (
            "#[derive(Debug)]\nstruct Point {\n    x: i32,\n    y: i32,\n}",
            "impl Point {\n    fn sum(&self) -> i32 {\n        self.x + self.y\n    }\n}",
            "enum Shape {\n    Dot,\n    Line,\n}",
            "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}",
        ),
        "fn big(mut x: i32) -> i32 {\n" + _body('x += {i}; // ünïcode 🙂 "{i}"') + "    x\n}",
    ),
    "c": Case(
        "c",
        "tree_sitter_c",
        '#include <stdio.h>\n#define NAME "héllo 🌍"',
        (
            "struct point {\n    int x;\n    int y;\n};",
            "typedef struct point point_t;",
            "int add(int a, int b) {\n    return a + b;\n}",
        ),
        "int big(int x) {\n" + _body('x = x + {i}; /* ünïcode 🙂 "{i}" */') + "    return x;\n}",
    ),
    "cpp": Case(
        "cpp",
        "tree_sitter_cpp",
        '#include <string>\nstatic const char* kName = "héllo 🌍";',
        (
            "namespace geo {\nint twice(int v) { return v * 2; }\n}",
            "class Greeter {\n public:\n  std::string greet() { return kName; }\n};",
            "template <typename T>\nT ident(T t) {\n  return t;\n}",
        ),
        "int big(int x) {\n" + _body('x = x + {i}; // ünïcode 🙂 "{i}"') + "  return x;\n}",
    ),
}

LANGS = sorted(CASES)


def _strategy(lang: str) -> CodeASTStrategy:
    require_extra("code", CASES[lang].module)
    strat = CodeASTStrategy()
    if strat._get_parser(lang) is None:
        pytest.skip(f"tree-sitter grammar for {lang} unavailable")
    return strat


def _source(case: Case, *, big: bool) -> str:
    parts = [case.header, *case.definitions]
    if big:
        parts.append(case.big)
    return "\n\n".join(parts) + "\n"


def _doc(lang: str, content: str) -> Document:
    return Document(id=lang, content=content, content_type="code", language=lang)


def _run(strat: CodeASTStrategy, doc: Document, **params) -> list[Chunk]:
    return strat.chunk(doc, ChunkConfig(name="code_ast", params=params))


def _assert_ordered_cover(doc: Document, chunks: list[Chunk]) -> None:
    """In order and covering all code; only code_window pieces of one unit may overlap."""
    prev_start = 0
    covered = [False] * len(doc.content)
    for c in chunks:
        assert doc.content[c.start_offset : c.end_offset] == c.text
        assert c.start_offset >= prev_start, "unordered chunks"
        prev_start = c.start_offset
        for j in range(c.start_offset, c.end_offset):
            covered[j] = True
    missed = "".join(ch for ch, cov in zip(doc.content, covered, strict=True) if not cov)
    assert not missed.strip(), f"uncovered code {missed.strip()[:60]!r}"


@pytest.mark.parametrize("lang", LANGS)
def test_definitions_are_units(lang: str) -> None:
    """merge_small=False with a roomy cap: exactly one chunk per top-level definition."""
    strat = _strategy(lang)
    case = CASES[lang]
    doc = _doc(lang, _source(case, big=False))
    chunks = _run(strat, doc, max_tokens=4096, merge_small=False)
    assert [c.text for c in chunks] == list(case.definitions)


@pytest.mark.parametrize("lang", LANGS)
def test_merge_small_covers_merges_and_caps(lang: str) -> None:
    strat = _strategy(lang)
    case = CASES[lang]
    doc = _doc(lang, _source(case, big=True))
    chunks = _run(strat, doc, max_tokens=SMALL_CAP, merge_small=True)
    _assert_ordered_cover(doc, chunks)
    for c in chunks:
        assert len(ENC.encode(c.text)) <= SMALL_CAP
    # The header and the small definitions fit together, so they merge into the first chunk(s)
    # instead of one chunk per definition.
    small = _source(case, big=False)
    n_small = sum(1 for c in chunks if c.end_offset <= len(small))
    assert n_small < 1 + len(case.definitions)
    assert case.header.splitlines()[0] in chunks[0].text
    # The oversized function is split into several code_window pieces.
    big_start = doc.content.index(case.big)
    assert sum(1 for c in chunks if c.start_offset >= big_start) >= 2


@pytest.mark.parametrize("lang", LANGS)
def test_merge_small_roomy_cap_is_one_chunk(lang: str) -> None:
    strat = _strategy(lang)
    doc = _doc(lang, _source(CASES[lang], big=False))
    chunks = _run(strat, doc, max_tokens=4096, merge_small=True)
    assert len(chunks) == 1
    assert chunks[0].text == doc.content.strip()


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("merge_small", [True, False])
@pytest.mark.parametrize("max_tokens", [16, 48, 512])
def test_offset_invariant_multibyte(lang: str, merge_small: bool, max_tokens: int) -> None:
    strat = _strategy(lang)
    doc = _doc(lang, _source(CASES[lang], big=True))
    chunks = _run(strat, doc, max_tokens=max_tokens, merge_small=merge_small)
    assert chunks
    for c in chunks:
        assert doc.content[c.start_offset : c.end_offset] == c.text


CONTAINERS = {
    "java": (
        "java",
        "int f",
        "class Shop {\n"
        + "".join(
            f"    int f{i}(int x) {{\n        return x + {i}; // 🙂 ü\n    }}\n" for i in range(12)
        )
        + "}\n",
    ),
    "rust": (
        "rust",
        "fn f",
        "impl Shop {\n"
        + "".join(
            f"    fn f{i}(x: i32) -> i32 {{\n        x + {i} // 🙂 ü\n    }}\n" for i in range(12)
        )
        + "}\n",
    ),
    "cpp": (
        "cpp",
        "int f",
        "namespace shop {\n"
        + "".join(f"int f{i}(int x) {{\n  return x + {i}; // 🙂 ü\n}}\n" for i in range(12))
        + "}\n",
    ),
    "typescript": (
        "typescript",
        "  f",
        "export class Shop {\n"
        + "".join(
            f"  f{i}(x: number): number {{\n    return x + {i}; // 🙂\n  }}\n" for i in range(12)
        )
        + "}\n",
    ),
}


@pytest.mark.parametrize("name", sorted(CONTAINERS))
@pytest.mark.parametrize("merge_small", [True, False])
def test_oversized_container_split_at_members(name: str, merge_small: bool) -> None:
    """An oversized class/impl/namespace splits one level deep at member boundaries."""
    lang, member_prefix, src = CONTAINERS[name]
    strat = _strategy(lang)
    doc = _doc(lang, src)
    cap = 64
    chunks = _run(strat, doc, max_tokens=cap, merge_small=merge_small)
    _assert_ordered_cover(doc, chunks)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(ENC.encode(c.text)) <= cap
    # Chunks after the first start exactly at a member (not mid-function like line windows),
    # or are the container's closing brace.
    member_starts = {doc.content.index(f"{member_prefix}{i}(") for i in range(12)}
    if member_prefix.startswith(" "):
        member_starts = {
            m + len(member_prefix) - len(member_prefix.lstrip()) for m in member_starts
        }
    for c in chunks[1:]:
        assert c.start_offset in member_starts or c.text.strip() == "}", c.text


def test_container_under_cap_is_not_split() -> None:
    strat = _strategy("java")
    doc = _doc("java", "class A {\n    void a() {}\n    void b() {}\n}\n")
    chunks = _run(strat, doc, max_tokens=512, merge_small=True)
    assert [c.text for c in chunks] == [doc.content.strip()]


def test_c_struct_semicolon_and_rust_attribute_glued() -> None:
    c_strat = _strategy("c")
    doc = _doc("c", "struct a { int x; };\nstruct b { int y; };\n")
    assert [c.text for c in _run(c_strat, doc, max_tokens=10, merge_small=True)] == [
        "struct a { int x; };",
        "struct b { int y; };",
    ]
    rs = _strategy("rust")
    doc = _doc("rust", "#[derive(Debug)]\n#[allow(dead_code)]\nstruct A;\n\nstruct B;\n")
    texts = [c.text for c in _run(rs, doc, max_tokens=4096, merge_small=False)]
    assert texts == ["#[derive(Debug)]\n#[allow(dead_code)]\nstruct A;", "struct B;"]


def test_sample_js_fixture_uses_ast() -> None:
    """The golden sample.js now takes the JavaScript AST path: function boundaries, not lines.

    With the default grid (512/1024 tokens) the whole file is one chunk either way, so the
    recorded golden spans are unchanged; a small cap shows the AST split.
    """
    from tests.golden.snapshot import load_docs

    strat = _strategy("javascript")
    doc = next(d for d in load_docs() if d.id == "sample.js")
    assert doc.language == "javascript"
    chunks = _run(strat, doc, max_tokens=24, merge_small=True)
    _assert_ordered_cover(doc, chunks)
    assert len(chunks) > 1
    for c in chunks[1:]:
        assert c.text.startswith("function f"), c.text


@pytest.mark.parametrize("language", [None, "", "cobol", "Kotlin"])
def test_unknown_language_falls_back_to_code_window(language: str | None) -> None:
    """No Python default: unknown/missing languages use code_window line windows."""
    from chunktuner.chunking.code_window import CodeWindowStrategy

    src = "def f():\n    return 1\n\n\ndef g():\n    return 2\n"
    doc = Document(id="u", content=src, content_type="code", language=language)
    cfg = ChunkConfig(name="code_ast", params={"max_tokens": 8, "merge_small": True})
    got = [(c.start_offset, c.end_offset) for c in CodeASTStrategy().chunk(doc, cfg)]
    want = [(c.start_offset, c.end_offset) for c in CodeWindowStrategy().chunk(doc, cfg)]
    assert got == want


def test_missing_grammar_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from chunktuner.chunking.code_window import CodeWindowStrategy

    real = importlib.import_module

    def fake_import(name: str, *a, **k):
        if name == "tree_sitter_go":
            raise ImportError("no go grammar")
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    strat = CodeASTStrategy()
    assert strat._get_parser("go") is None
    doc = _doc("go", _source(CASES["go"], big=True))
    cfg = ChunkConfig(name="code_ast", params={"max_tokens": SMALL_CAP, "merge_small": True})
    got = [(c.start_offset, c.end_offset) for c in strat.chunk(doc, cfg)]
    want = [(c.start_offset, c.end_offset) for c in CodeWindowStrategy().chunk(doc, cfg)]
    assert got == want


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("python", "python"),
        ("PY", "python"),
        ("js", "javascript"),
        ("ts", "typescript"),
        ("tsx", "tsx"),
        ("golang", "go"),
        ("rs", "rust"),
        ("C++", "cpp"),
        ("c", "c"),
        ("java", "java"),
        ("", None),
        (None, None),
        ("kotlin", None),
    ],
)
def test_normalize_language(raw: str | None, want: str | None) -> None:
    assert normalize_language(raw) == want
