"""AST-aware code chunks via tree-sitter (``code`` optional extra).

Supported languages: Python, JavaScript, TypeScript, TSX, Go, Java, Rust, C and C++. Each has a
table of top-level definition node types; other languages (or a missing grammar) fall back to
``code_window`` line windows.
"""

import importlib
from dataclasses import dataclass
from typing import Any

import tiktoken

from chunktuner.chunking.validation import validate_chunk_offsets, validate_content_type
from chunktuner.models import Chunk, ChunkConfig, Document


@dataclass(frozen=True)
class _LangSpec:
    """Per-language tree-sitter settings for top-level chunking."""

    module: str
    entry: str
    # Top-level node types that are one unit each (in both merge modes).
    definitions: frozenset[str]
    # Extra definition types used only with merge_small (Python: decorated_definition).
    merge_definitions: frozenset[str] = frozenset()
    # Nodes that wrap a definition (``export class ...``): a definition when a named child is one.
    wrappers: frozenset[str] = frozenset()
    # Definitions whose ``body`` members are split one level deep when the unit is too big.
    containers: frozenset[str] = frozenset()
    # Nodes glued to the following definition (attributes) / preceding one (``;`` after a struct).
    prefixes: frozenset[str] = frozenset()
    suffixes: frozenset[str] = frozenset()


def _fs(*names: str) -> frozenset[str]:
    return frozenset(names)


_JS_DEFS = _fs("function_declaration", "generator_function_declaration", "class_declaration")
_TS_DEFS = _JS_DEFS | _fs(
    "abstract_class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
    "internal_module",
    "module",
    "ambient_declaration",
)
_TS_CONTAINERS = _fs(
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "internal_module",
    "module",
)
_C_DEFS = _fs(
    "function_definition",
    "type_definition",
    "struct_specifier",
    "enum_specifier",
    "union_specifier",
)
_CPP_DEFS = _C_DEFS | _fs("class_specifier", "namespace_definition", "template_declaration")

_SPECS: dict[str, _LangSpec] = {
    "python": _LangSpec(
        module="tree_sitter_python",
        entry="language",
        definitions=_fs("function_definition", "class_definition"),
        merge_definitions=_fs("decorated_definition"),
    ),
    "javascript": _LangSpec(
        module="tree_sitter_javascript",
        entry="language",
        definitions=_JS_DEFS,
        wrappers=_fs("export_statement"),
        containers=_fs("class_declaration"),
    ),
    "typescript": _LangSpec(
        module="tree_sitter_typescript",
        entry="language_typescript",
        definitions=_TS_DEFS,
        wrappers=_fs("export_statement", "expression_statement"),
        containers=_TS_CONTAINERS,
    ),
    "tsx": _LangSpec(
        module="tree_sitter_typescript",
        entry="language_tsx",
        definitions=_TS_DEFS,
        wrappers=_fs("export_statement", "expression_statement"),
        containers=_TS_CONTAINERS,
    ),
    "go": _LangSpec(
        module="tree_sitter_go",
        entry="language",
        definitions=_fs("function_declaration", "method_declaration", "type_declaration"),
    ),
    "java": _LangSpec(
        module="tree_sitter_java",
        entry="language",
        definitions=_fs(
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "annotation_type_declaration",
        ),
        containers=_fs(
            "class_declaration", "interface_declaration", "enum_declaration", "record_declaration"
        ),
    ),
    "rust": _LangSpec(
        module="tree_sitter_rust",
        entry="language",
        definitions=_fs(
            "function_item",
            "struct_item",
            "enum_item",
            "union_item",
            "impl_item",
            "trait_item",
            "mod_item",
            "macro_definition",
            "type_item",
            "const_item",
            "static_item",
        ),
        containers=_fs("impl_item", "trait_item", "mod_item"),
        prefixes=_fs("attribute_item"),
    ),
    "c": _LangSpec(
        module="tree_sitter_c",
        entry="language",
        definitions=_C_DEFS,
        containers=_fs("struct_specifier", "union_specifier"),
        suffixes=_fs(";"),
    ),
    "cpp": _LangSpec(
        module="tree_sitter_cpp",
        entry="language",
        definitions=_CPP_DEFS,
        containers=_fs("namespace_definition", "class_specifier", "struct_specifier"),
        suffixes=_fs(";"),
    ),
}

_ALIASES: dict[str, str] = {
    "py": "python",
    "js": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "cxx": "cpp",
}


def normalize_language(language: str | None) -> str | None:
    """Canonical code_ast language name, or ``None`` when unknown/empty."""
    lang = (language or "").strip().lower()
    lang = _ALIASES.get(lang, lang)
    return lang if lang in _SPECS else None


# A unit is (start_char, end_char, container_node_or_None).
_Unit = tuple[int, int, Any]


class CodeASTStrategy:
    """tree-sitter top-level definitions per language, with token-capped fallback splits."""

    name = "code_ast"
    supported_content_types = ["code"]
    description = (
        "Top-level functions/classes/types as chunks via tree-sitter (Python, JavaScript, "
        "TypeScript/TSX, Go, Java, Rust, C, C++); merge_small covers module-level code and "
        "merges small units up to max_tokens. Other languages use code_window."
    )

    def __init__(self, encoding_name: str = "cl100k_base"):
        self._encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)
        self._parsers: dict[str, Any] = {}
        # Python parser loaded eagerly; ``None`` when tree-sitter is not installed.
        self._parser = self._get_parser("python")

    def _get_parser(self, lang: str) -> Any:
        if lang in self._parsers:
            return self._parsers[lang]
        parser = None
        spec = _SPECS[lang]
        try:
            from tree_sitter import Language, Parser

            grammar = importlib.import_module(spec.module)
            parser = Parser(Language(getattr(grammar, spec.entry)()))
        except (ImportError, AttributeError, ValueError):
            parser = None
        self._parsers[lang] = parser
        return parser

    def chunk(self, doc: Document, config: ChunkConfig) -> list[Chunk]:
        """Emit definition chunks from the AST; unknown languages fall back to line windows.

        With ``merge_small=True`` the whole file is covered: top-level definitions and the runs
        of other top-level code between them (imports, constants, statements) are greedily
        merged while the merged span stays within ``max_tokens``. An oversized container
        (class, impl, namespace, ...) is split one level deep into its members first.
        """
        validate_content_type(self.name, self.supported_content_types, doc.content_type)
        max_tokens = int(config.params.get("max_tokens", 512))
        merge_small = bool(config.params.get("merge_small", False))
        lang = normalize_language(doc.language)
        parser = self._get_parser(lang) if lang is not None else None
        if parser is None:
            return self._fallback_chunks(doc, config)
        spec = _SPECS[lang]
        b = doc.content.encode("utf8")
        root = parser.parse(b).root_node

        def to_char(byte_off: int) -> int:
            return len(b[:byte_off].decode("utf8"))

        if merge_small:
            chunks = self._merged_chunks(doc, root, to_char, max_tokens, spec)
        else:
            chunks = self._definition_chunks(doc, root, to_char, max_tokens, spec)
        if not chunks:
            return self._fallback_chunks(doc, config)
        validate_chunk_offsets(doc, chunks)
        return chunks

    def _fallback_chunks(self, doc: Document, config: ChunkConfig) -> list[Chunk]:
        out = self._fallback().chunk(doc, config)
        validate_chunk_offsets(doc, out)
        return out

    @staticmethod
    def _as_definition(node: Any, defs: frozenset[str], spec: _LangSpec) -> Any:
        """The definition node for ``node`` (itself or a wrapped child), else ``None``."""
        if node.type in defs:
            return node
        if node.type in spec.wrappers:
            for child in node.named_children:
                if child.type in defs:
                    return child
        return None

    def _definition_chunks(
        self, doc: Document, root: Any, to_char: Any, max_tokens: int, spec: _LangSpec
    ) -> list[Chunk]:
        """One chunk per top-level definition (``merge_small=False``); other code is skipped.

        An oversized container is split one level deep and its pieces merged up to the cap.
        """
        chunks: list[Chunk] = []
        for start_c, end_c, node, is_def in self._top_level_units(
            root, to_char, spec, spec.definitions
        ):
            if is_def:
                pieces = self._expand(doc, (start_c, end_c, node), to_char, max_tokens)
                self._emit_units(doc, pieces, max_tokens, chunks)
        return chunks

    def _merged_chunks(
        self, doc: Document, root: Any, to_char: Any, max_tokens: int, spec: _LangSpec
    ) -> list[Chunk]:
        """Cover every top-level node: definitions and in-between code runs, greedily merged."""
        expanded: list[_Unit] = []
        for start_c, end_c, node, _ in self._top_level_units(
            root, to_char, spec, spec.definitions | spec.merge_definitions
        ):
            expanded.extend(self._expand(doc, (start_c, end_c, node), to_char, max_tokens))
        chunks: list[Chunk] = []
        self._emit_units(doc, expanded, max_tokens, chunks)
        return chunks

    def _top_level_units(
        self, root: Any, to_char: Any, spec: _LangSpec, targets: frozenset[str]
    ) -> list[tuple[int, int, Any, bool]]:
        """Top-level ``(start_c, end_c, container_or_None, is_definition)`` units in order.

        Each definition (``targets``, or a wrapper around one) is a unit; consecutive other
        nodes form one run unit. ``spec.prefixes`` (attributes) are glued to the following
        definition and ``spec.suffixes`` (a ``;`` after a C struct) to the preceding one.
        """
        units: list[tuple[int, int, Any, bool]] = []
        run: list[int] | None = None  # [start_c, end_c] of the current non-definition run
        prefix: list[int] | None = None  # [start_c, end_c] of attributes glued to the next def
        last_is_def = False
        for child in root.children:
            start_c, end_c = to_char(child.start_byte), to_char(child.end_byte)
            if end_c <= start_c:
                continue
            if child.type in spec.suffixes and last_is_def:
                s, _, node, _ = units[-1]
                units[-1] = (s, end_c, node, True)
                continue
            last_is_def = False
            if child.type in spec.prefixes:
                if run is not None:
                    units.append((run[0], run[1], None, False))
                    run = None
                if prefix is None:
                    prefix = [start_c, end_c]
                else:
                    prefix[1] = end_c
                continue
            inner = self._as_definition(child, targets, spec)
            if inner is not None:
                if run is not None:
                    units.append((run[0], run[1], None, False))
                    run = None
                start = prefix[0] if prefix is not None else start_c
                prefix = None
                units.append((start, end_c, self._container(inner, spec), True))
                last_is_def = True
            elif prefix is not None:  # attributes not followed by a definition: plain code
                run = [prefix[0], end_c]
                prefix = None
            elif run is None:
                run = [start_c, end_c]
            else:
                run[1] = end_c
        if prefix is not None:  # trailing attributes (a prefix always flushes ``run``)
            run = prefix
        if run is not None:
            units.append((run[0], run[1], None, False))
        return units

    @staticmethod
    def _container(node: Any, spec: _LangSpec) -> Any:
        return node if node.type in spec.containers else None

    def _expand(self, doc: Document, unit: _Unit, to_char: Any, max_tokens: int) -> list[_Unit]:
        """Split an oversized container unit one level deep: header, members, closing piece.

        The pieces tile ``[start, end)`` (a member runs up to the next member's start, minus
        trailing whitespace), so separators such as ``,`` stay covered. Non-containers, units
        within ``max_tokens`` and containers without members are returned unchanged.
        """
        start_c, end_c, node = unit
        if node is None or self._count(doc.content[start_c:end_c]) <= max_tokens:
            return [(start_c, end_c, None)]
        body = node.child_by_field_name("body")
        members = list(body.named_children) if body is not None else []
        members = [m for m in members if m.end_byte > m.start_byte]
        if not members:
            return [(start_c, end_c, None)]
        bounds = [to_char(m.start_byte) for m in members]
        pieces: list[_Unit] = []
        if bounds[0] > start_c:
            pieces.append((start_c, bounds[0], None))
        for i, m_start in enumerate(bounds):
            if i + 1 < len(bounds):
                m_end = bounds[i + 1]
                while m_end > m_start and doc.content[m_end - 1].isspace():
                    m_end -= 1
            else:
                m_end = to_char(members[i].end_byte)
            pieces.append((m_start, m_end, None))
        last_end = to_char(members[-1].end_byte)
        if end_c > last_end:
            pieces.append((last_end, end_c, None))
        return [p for p in pieces if p[1] > p[0]]

    def _emit_units(
        self, doc: Document, units: list[_Unit], max_tokens: int, chunks: list[Chunk]
    ) -> None:
        """Greedily merge consecutive units while the merged span fits ``max_tokens``."""
        cur: tuple[int, int] | None = None
        for start_c, end_c, _ in units:
            if cur is not None and self._count(doc.content[cur[0] : end_c]) <= max_tokens:
                cur = (cur[0], end_c)
                continue
            if cur is not None:
                self._emit_span(doc, cur[0], cur[1], max_tokens, chunks)
                cur = None
            if self._count(doc.content[start_c:end_c]) > max_tokens:
                self._emit_span(doc, start_c, end_c, max_tokens, chunks)
            else:
                cur = (start_c, end_c)
        if cur is not None:
            self._emit_span(doc, cur[0], cur[1], max_tokens, chunks)

    def _count(self, text: str) -> int:
        return len(self._enc.encode(text))

    def _emit_span(
        self, doc: Document, start_c: int, end_c: int, max_tokens: int, chunks: list[Chunk]
    ) -> None:
        """Append ``doc.content[start_c:end_c]`` as one chunk, or code_window pieces if too big."""
        text = doc.content[start_c:end_c]
        n_tokens = self._count(text)
        if n_tokens > max_tokens:
            subdoc = Document(
                id=doc.id,
                content=text,
                content_type="code",
                path=doc.path,
                language=doc.language,
                metadata=doc.metadata,
            )
            for c in self._fallback().chunk(
                subdoc,
                ChunkConfig(
                    name="code_window", params={"max_tokens": max_tokens, "overlap_lines": 2}
                ),
            ):
                chunks.append(
                    Chunk.from_document(
                        doc,
                        id=f"{doc.id}_ast_{len(chunks)}",
                        start_offset=start_c + c.start_offset,
                        end_offset=start_c + c.end_offset,
                        tokens=c.tokens,
                    )
                )
            return
        chunks.append(
            Chunk.from_document(
                doc,
                id=f"{doc.id}_ast_{len(chunks)}",
                start_offset=start_c,
                end_offset=end_c,
                tokens=n_tokens,
            )
        )

    def _fallback(self):
        from chunktuner.chunking.code_window import CodeWindowStrategy

        return CodeWindowStrategy(encoding_name=self._encoding_name)

    def param_schema(self) -> dict[str, Any]:
        return {
            "max_tokens": {"type": "integer", "minimum": 16},
            "merge_small": {
                "type": "boolean",
                "description": (
                    "Cover the whole file (incl. imports/module code) and merge consecutive "
                    "top-level units up to max_tokens. Default false: definitions only."
                ),
            },
        }

    def default_param_grid(self) -> list[dict]:
        return [{"max_tokens": m, "merge_small": True} for m in (512, 1024)]
