"""JSON-RPC tests of the MCP server through the SDK v2 in-process ``mcp.Client``."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tests._extras import require_extra

require_extra(
    "mcp", "mcp.server.mcpserver", reason="mcp>=2 (MCPServer + in-process Client) required"
)

from mcp import Client  # noqa: E402
from mcp.types import CallToolResult, TextContent  # noqa: E402

from chunktuner.mcp.server import create_mcp_app  # noqa: E402


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> str:
    """Client connect mode: ``legacy`` = JSON-RPC over ``InMemoryTransport`` with the initialize
    handshake (2025-11-25 and earlier); ``auto`` = the 2026-07-28 in-process dispatcher."""
    return request.param


def _tool_payload(result: CallToolResult) -> Any:
    """Decode tool output.

    The SDK splits a list result into one ``TextContent`` block per item.
    """
    assert result.content, "tool returned empty content"
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        else:
            raise AssertionError(f"unexpected content block type: {type(block)}")
    joined = "".join(parts).strip()
    if not joined:
        return None
    if not (joined.startswith("{") or joined.startswith("[")):
        return joined
    decoder = json.JSONDecoder()
    values: list[Any] = []
    idx = 0
    while idx < len(joined):
        while idx < len(joined) and joined[idx].isspace():
            idx += 1
        if idx >= len(joined):
            break
        obj, end = decoder.raw_decode(joined, idx)
        values.append(obj)
        idx = end
    if len(values) == 1:
        return values[0]
    return values


def test_mcp_session_lists_chunktuner_tools(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.list_tools()
            names = {t.name for t in listed.tools}
            assert names >= {
                "list_strategies",
                "preview_chunks",
                "evaluate_chunking",
                "recommend_config",
            }

    asyncio.run(body())


def test_mcp_session_list_strategies(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            raw = await session.call_tool("list_strategies", {"content_type": None})
            assert raw.is_error is False
            rows = _tool_payload(raw)
            assert isinstance(rows, list)
            names = {r["name"] for r in rows}
            assert "fixed_tokens" in names
            assert "recursive_character" in names

    asyncio.run(body())


def test_mcp_session_preview_chunks(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            raw = await session.call_tool(
                "preview_chunks",
                {
                    "text": "alpha beta " * 20,
                    "strategy_name": "fixed_tokens",
                    "config": {"max_tokens": 16, "overlap_tokens": 0},
                },
            )
            assert raw.is_error is False
            chunks = _tool_payload(raw)
            assert isinstance(chunks, list) and chunks
            assert "start_offset" in chunks[0]

    asyncio.run(body())


def test_mcp_session_recommend_rejects_path_outside_base(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    f = corpus / "a.md"
    f.write_text("# Hi\n")
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(corpus))

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "x.md"
    outside.write_text("nope")

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            ok = await session.call_tool(
                "recommend_config",
                {
                    "path": str(f),
                    "use_case": "rag_qa",
                    "strategies": ["fixed_tokens"],
                    "max_docs": 1,
                },
            )
            assert ok.is_error is False

            bad = await session.call_tool(
                "recommend_config",
                {
                    "path": str(outside),
                    "use_case": "rag_qa",
                    "strategies": ["fixed_tokens"],
                    "max_docs": 1,
                },
            )
            assert bad.is_error is True

    asyncio.run(body())


def test_mcp_session_evaluate_with_new_optional_fields(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chunktuner.mcp import service

    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    (corpus / "b.txt").write_text("Beta sentence about rivers. " * 40)
    ds = base / "ds.json"
    ds.write_text(
        json.dumps(
            {
                "queries": [
                    {"question": "apples?", "document_id": "a.txt", "answer_spans": [[0, 40]]}
                ]
            }
        )
    )
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.list_tools()
            ev_tool = next(t for t in listed.tools if t.name == "evaluate_chunking")
            props = ev_tool.input_schema["properties"]
            assert {"dataset_path", "generate_dataset", "retrieval_scope", "use_cache"} <= set(
                props
            )
            assert "does NOT affect metrics" in props["top_k"]["description"]
            preview_tool = next(t for t in listed.tools if t.name == "preview_chunks")
            assert "content_type" in preview_tool.input_schema["properties"]

            raw = await session.call_tool(
                "evaluate_chunking",
                {
                    "path": str(corpus),
                    "strategies": ["fixed_tokens"],
                    "content_type": "text",
                    "dataset_path": str(ds),
                    "retrieval_scope": "corpus",
                    "use_cache": False,
                },
            )
            assert raw.is_error is False
            out = _tool_payload(raw)
            assert out["dataset_summary"] == {"queries": 1, "source": "user_provided"}
            assert isinstance(out["warnings"], list)
            assert not any("trivial" in w for w in out["warnings"])
            assert out["results"]

            default = _tool_payload(
                await session.call_tool(
                    "evaluate_chunking", {"path": str(corpus), "strategies": ["fixed_tokens"]}
                )
            )
            assert any("trivial" in w for w in default["warnings"])

            bad = await session.call_tool(
                "evaluate_chunking",
                {"path": str(corpus), "retrieval_scope": "global"},
            )
            assert bad.is_error is True

    asyncio.run(body())


def test_mcp_session_retrieval_mode_and_reranker(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chunktuner.mcp import service

    require_extra("bm25", "bm25s")
    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    (corpus / "b.txt").write_text("Beta sentence about rivers. " * 40)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.list_tools()
            for name in ("evaluate_chunking", "recommend_config"):
                tool = next(t for t in listed.tools if t.name == name)
                props = tool.input_schema["properties"]
                assert {"retrieval_mode", "reranker"} <= set(props)
                assert "retrieval_mode" not in tool.input_schema.get("required", [])
                assert "reranker" not in tool.input_schema.get("required", [])
                assert props["retrieval_mode"]["default"] == "dense"
                assert set(props["retrieval_mode"]["enum"]) == {"dense", "bm25", "hybrid"}
                assert "'bm25' extra" in props["retrieval_mode"]["description"]
                assert "local:<hf-model-id>" in props["reranker"]["description"]
                assert "may cost money" in props["reranker"]["description"]

            raw = await session.call_tool(
                "evaluate_chunking",
                {
                    "path": str(corpus),
                    "strategies": ["fixed_tokens"],
                    "retrieval_mode": "bm25",
                    "reranker": "dummy",
                    "use_cache": False,
                },
            )
            assert raw.is_error is False
            out = _tool_payload(raw)
            assert out["results"]
            for r in out["results"]:
                assert r["metrics"]["retrieval_mode"] == "bm25"
                assert r["metrics"]["reranker"] == "dummy/rerank"

            bad_mode = await session.call_tool(
                "evaluate_chunking",
                {"path": str(corpus), "retrieval_mode": "sparse"},
            )
            assert bad_mode.is_error is True

            bad_reranker = await session.call_tool(
                "evaluate_chunking",
                {"path": str(corpus), "strategies": ["fixed_tokens"], "reranker": "local:"},
            )
            assert bad_reranker.is_error is True
            assert "local:" in "".join(
                b.text for b in bad_reranker.content if isinstance(b, TextContent)
            )

            outside = await session.call_tool(
                "recommend_config",
                {"path": str(tmp_path), "retrieval_mode": "hybrid", "reranker": "dummy"},
            )
            assert outside.is_error is True

    asyncio.run(body())


def test_mcp_session_embedding_mode(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chunktuner.mcp import service

    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    (corpus / "b.txt").write_text("Beta sentence about rivers. " * 40)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.list_tools()
            for name in ("evaluate_chunking", "recommend_config"):
                tool = next(t for t in listed.tools if t.name == name)
                props = tool.input_schema["properties"]
                assert "embedding_mode" in props
                assert "embedding_mode" not in tool.input_schema.get("required", [])
                assert props["embedding_mode"]["default"] == "independent"
                assert set(props["embedding_mode"]["enum"]) == {"independent", "contextualized"}
                desc = props["embedding_mode"]["description"]
                assert "local:<hf-model-id>" in desc
                assert "voyage/voyage-context-4" in desc
                assert "bm25" in desc

            raw = await session.call_tool(
                "evaluate_chunking",
                {
                    "path": str(corpus),
                    "strategies": ["fixed_tokens"],
                    "embedding_mode": "contextualized",
                    "use_cache": False,
                },
            )
            assert raw.is_error is False
            out = _tool_payload(raw)
            assert out["results"]
            for r in out["results"]:
                assert r["metrics"]["embedding_mode"] == "contextualized"
                assert r["metrics"]["retrieval_mode"] == "dense"

            conflict = await session.call_tool(
                "evaluate_chunking",
                {
                    "path": str(corpus),
                    "strategies": ["fixed_tokens"],
                    "embedding_mode": "contextualized",
                    "retrieval_mode": "bm25",
                },
            )
            assert conflict.is_error is True
            assert "bm25" in "".join(b.text for b in conflict.content if isinstance(b, TextContent))

            bad_mode = await session.call_tool(
                "recommend_config",
                {"path": str(corpus), "embedding_mode": "late"},
            )
            assert bad_mode.is_error is True

    asyncio.run(body())


def test_mcp_session_generation_metrics(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import litellm

    from chunktuner.eval import ragas_bridge
    from chunktuner.mcp import service

    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    (corpus / "b.txt").write_text("Beta sentence about rivers. " * 40)
    ds = base / "ds.json"
    ds.write_text(
        json.dumps(
            {
                "queries": [
                    {"question": "apples?", "document_id": "a.txt", "answer_spans": [[0, 50]]}
                ]
            }
        )
    )
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")
    calls: list[dict] = []

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        msg = SimpleNamespace(content="Apples.")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(ragas_bridge, "ragas_installed", lambda: True)
    monkeypatch.setattr(service, "ragas_installed", lambda: True)
    monkeypatch.setattr(
        ragas_bridge.RagasBridge,
        "compute",
        lambda self, *a, **k: {"faithfulness": 0.9, "answer_relevancy": 0.8},
    )

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.list_tools()
            for name in ("evaluate_chunking", "recommend_config"):
                tool = next(t for t in listed.tools if t.name == name)
                props = tool.input_schema["properties"]
                assert props["generation_metrics"]["type"] == "boolean"
                assert props["generation_metrics"]["default"] is False
                assert "generation_metrics" not in tool.input_schema.get("required", [])
                assert "ragas" in props["generation_metrics"]["description"]

            args = {
                "path": str(corpus),
                "strategies": ["fixed_tokens"],
                "dataset_path": str(ds),
                "generation_metrics": True,
                "use_cache": False,
            }
            est = await session.call_tool("evaluate_chunking", {**args, "dry_run": True})
            assert est.is_error is False
            assert _tool_payload(est)["generation_llm_calls"] > 0
            assert not calls

            raw = await session.call_tool("evaluate_chunking", args)
            assert raw.is_error is False
            out = _tool_payload(raw)
            assert calls
            for r in out["results"]:
                assert r["metrics"]["faithfulness"] == 0.9
                assert r["metrics"]["answer_relevancy"] == 0.8

            rec = await session.call_tool("recommend_config", args)
            assert rec.is_error is False
            assert _tool_payload(rec)["best"]["metrics"]["faithfulness"] == 0.9

            monkeypatch.setattr(service, "ragas_installed", lambda: False)
            missing = await session.call_tool("evaluate_chunking", args)
            assert missing.is_error is True
            text = "".join(b.text for b in missing.content if isinstance(b, TextContent))
            assert "chunktuner[ragas]" in text

    asyncio.run(body())


def test_mcp_session_url_gate_and_repo(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service
    from chunktuner.models import Document

    calls: list[str] = []

    def fake(self: object, url: str, *, timeout: float = 30.0) -> Document:
        calls.append(url)
        return Document(
            id="u", content="Remote text body. " * 40, content_type="text", source_url=url
        )

    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("CHUNK_TUNER_ALLOW_URLS", raising=False)
    monkeypatch.setattr(service.URLIngestor, "ingest_url", fake)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "v.js").write_text("function v() { return 1; }\n")
    (tmp_path / "m.py").write_text("def f():\n    return 1\n" * 10)
    url = "https://example.com/a.txt"
    args = {"path": url, "strategies": ["fixed_tokens"], "dry_run": True}

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
            for name in ("evaluate_chunking", "recommend_config"):
                props = tools[name].input_schema["properties"]
                assert "repo" in props
                assert "repo" not in tools[name].input_schema.get("required", [])
            assert "url" in tools["preview_chunks"].input_schema["properties"]

            off = await session.call_tool("evaluate_chunking", args)
            assert off.is_error is True
            assert "CHUNK_TUNER_ALLOW_URLS=1" in _tool_payload(off)
            assert calls == []

            monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
            on = await session.call_tool("evaluate_chunking", args)
            assert on.is_error is False
            assert calls == [url]

            repo = await session.call_tool(
                "evaluate_chunking",
                {"path": str(tmp_path), "repo": True, "strategies": ["code_window"]},
            )
            assert repo.is_error is False
            bad = await session.call_tool("recommend_config", {"path": url, "repo": True})
            assert bad.is_error is True

    asyncio.run(body())


def _text(result: CallToolResult) -> str:
    return "".join(b.text for b in result.content if isinstance(b, TextContent))


# Tool input contract (names, fields, defaults; "<req>" = required). Optional fields may be
# added; nothing here may be removed or renamed without a version bump.
_EVAL_FIELDS = {
    "path": "<req>",
    "use_case": "rag_qa",
    "content_type": None,
    "strategies": None,
    "max_docs": 20,
    "top_k": 5,
    "embedding_model": None,
    "dataset_path": None,
    "generate_dataset": False,
    "retrieval_scope": "document",
    "retrieval_mode": "dense",
    "reranker": None,
    "embedding_mode": "independent",
    "use_cache": True,
    "generation_metrics": False,
    "repo": False,
}
_TOOL_CONTRACT = {
    "list_strategies": {"content_type": None},
    "preview_chunks": {
        "strategy_name": "<req>",
        "text": None,
        "config": None,
        "content_type": "markdown",
        "url": None,
    },
    "evaluate_chunking": {**_EVAL_FIELDS, "dry_run": False},
    "recommend_config": _EVAL_FIELDS,
}


def test_mcp_tool_input_contract_and_output_schema(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert set(tools) == set(_TOOL_CONTRACT)
            for name, fields in _TOOL_CONTRACT.items():
                schema = tools[name].input_schema
                required = set(schema.get("required", []))
                got = {
                    k: "<req>" if k in required else v.get("default")
                    for k, v in schema["properties"].items()
                }
                assert got == fields, name
                # The injected MCP Context never leaks into the schema.
                assert "ctx" not in schema["properties"]
                out = tools[name].output_schema
                assert out is not None and out["type"] == "object", name

    asyncio.run(body())


def test_mcp_structured_content(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            listed = await session.call_tool("list_strategies", {})
            assert listed.is_error is False
            sc = listed.structured_content
            assert isinstance(sc, dict) and set(sc) == {"result"}
            assert sc["result"] == _tool_payload(listed)

            prev = await session.call_tool(
                "preview_chunks",
                {"text": "alpha beta " * 20, "strategy_name": "fixed_tokens"},
            )
            sc = prev.structured_content
            assert isinstance(sc, dict) and set(sc) == {"result"}
            assert [c["text"] for c in sc["result"]] == [
                json.loads(b.text)["text"] for b in prev.content if isinstance(b, TextContent)
            ]

    asyncio.run(body())


_USE_CASE_ERROR = (
    "Unknown use_case 'bogus'. Valid choices: ['rag_qa', 'search', 'summarization', 'code_assist']"
)


def test_mcp_dict_tool_structured_content_and_error_text(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service

    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    outside = tmp_path / "outside.txt"
    outside.write_text("nope")
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.delenv("CHUNK_TUNER_ALLOW_URLS", raising=False)
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")

    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            est = await session.call_tool(
                "evaluate_chunking",
                {"path": str(corpus), "strategies": ["fixed_tokens"], "dry_run": True},
            )
            assert est.is_error is False
            assert est.structured_content == _tool_payload(est)
            assert "total_tokens" in est.structured_content

            # Caller errors keep their message (SDK v2 masks plain exceptions otherwise).
            cases = [
                ("recommend_config", {"path": str(outside)}, "CHUNK_TUNER_BASE_DIR"),
                (
                    "evaluate_chunking",
                    {"path": str(corpus), "strategies": ["nope"]},
                    "Unknown strategy name(s)",
                ),
                (
                    "evaluate_chunking",
                    {"path": "https://example.com/x"},
                    "CHUNK_TUNER_ALLOW_URLS=1",
                ),
                ("preview_chunks", {"strategy_name": "fixed_tokens"}, "exactly one of text or url"),
                (
                    "evaluate_chunking",
                    {"path": str(corpus), "dataset_path": "x.json", "generate_dataset": True},
                    "mutually exclusive",
                ),
                *(
                    (tool, {"path": str(corpus), "use_case": "bogus"}, _USE_CASE_ERROR)
                    for tool in ("evaluate_chunking", "recommend_config")
                ),
            ]
            for tool, args, needle in cases:
                res = await session.call_tool(tool, args)
                assert res.is_error is True, (tool, args)
                assert needle in _text(res), (tool, _text(res))

            unknown = await session.call_tool("no_such_tool", {})
            assert unknown.is_error is True

    asyncio.run(body())


def test_mcp_recommend_config_progress(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service

    base = tmp_path / "base"
    corpus = base / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("Alpha sentence about apples. " * 40)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(base))
    monkeypatch.setattr(service, "mcp_cache_dir", lambda: tmp_path / "cache")
    args = {"path": str(corpus), "strategies": ["fixed_tokens"], "use_cache": False}

    async def body() -> None:
        events: list[tuple[float, float | None, str | None]] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            events.append((progress, total, message))

        async with Client(create_mcp_app(), mode=mode) as session:
            plain = await session.call_tool("recommend_config", args)
            assert plain.is_error is False
            assert events == []

            rec = await session.call_tool("recommend_config", args, progress_callback=on_progress)
            assert rec.is_error is False
            # Baseline fixed_tokens 512/0 + the 8 other fixed_tokens grid configs.
            assert [e[0] for e in events] == list(range(1, 10))
            assert {e[1] for e in events} == {9}
            assert all(e[2] and e[2].startswith("fixed_tokens ") for e in events)
            out = _tool_payload(rec)
            best = _tool_payload(plain)["best"]
            assert out["best"]["config"] == best["config"]
            assert out["best"]["score"] == best["score"]

            events.clear()
            ev = await session.call_tool("evaluate_chunking", args, progress_callback=on_progress)
            assert ev.is_error is False
            assert [e[0] for e in events] == list(range(1, 10))
            assert len(_tool_payload(ev)["results"]) == 9

    asyncio.run(body())


def test_mcp_resources_and_prompts(mode: str) -> None:
    async def body() -> None:
        async with Client(create_mcp_app(), mode=mode) as session:
            uris = sorted(str(r.uri) for r in (await session.list_resources()).resources)
            assert uris == ["doc://metrics_guide", "doc://overview", "doc://strategy_guidelines"]
            for uri in uris:
                read = await session.read_resource(uri)
                assert read.contents and read.contents[0].text.startswith("# ")
            prompts = {p.name: p for p in (await session.list_prompts()).prompts}
            assert set(prompts) == {"explain_chunking_results", "design_eval_questions"}
            got = await session.get_prompt(
                "explain_chunking_results", {"best_strategy": "fixed_tokens 512"}
            )
            assert "fixed_tokens 512" in got.messages[0].content.text

    asyncio.run(body())


def test_mcp_stdio_subprocess(tmp_path: Path) -> None:
    """Spawn ``python -m chunktuner.mcp.server`` and talk JSON-RPC over real stdin/stdout."""
    import sys

    from mcp import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "chunktuner.mcp.server"],
        env={"CHUNK_TUNER_BASE_DIR": str(tmp_path)},
    )

    async def body() -> None:
        async with Client(params, mode="legacy") as session:
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == set(_TOOL_CONTRACT)
            res = await session.call_tool("list_strategies", {"content_type": "text"})
            assert res.is_error is False
            assert "fixed_tokens" in {r["name"] for r in res.structured_content["result"]}

    asyncio.run(asyncio.wait_for(body(), timeout=60))


def test_run_without_mcp_prints_install_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from chunktuner.mcp import server

    assert server._mcp_available() is True
    monkeypatch.setattr(server, "_mcp_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        server.run()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "chunktuner[mcp]" in captured.err
