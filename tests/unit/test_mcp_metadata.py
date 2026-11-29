"""MCP Registry server.json and .mcpb bundle metadata stay in sync with the package."""

import json
import re
import shutil
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVER_JSON = ROOT / "server.json"
MANIFEST = ROOT / "packaging" / "mcpb" / "manifest.json"
BUNDLE = ROOT / "packaging" / "mcpb" / "pyproject.toml"
NAME = "io.github.shantanu-deshmukh/chunktuner"


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_versions_match_pyproject() -> None:
    version = _pyproject()["project"]["version"]
    server = json.loads(SERVER_JSON.read_text())
    assert server["version"] == version
    assert [p["version"] for p in server["packages"]] == [version]
    assert json.loads(MANIFEST.read_text())["version"] == version
    bundle = tomllib.loads(BUNDLE.read_text())["project"]
    assert bundle["version"] == version
    assert bundle["dependencies"] == [f"chunktuner[mcp]=={version}"]


def test_server_json_registry_rules() -> None:
    server = json.loads(SERVER_JSON.read_text())
    assert server["$schema"].endswith("/schemas/2025-12-11/server.schema.json")
    assert server["name"] == NAME
    assert 1 <= len(server["description"]) <= 100
    (pkg,) = server["packages"]
    assert pkg["registryType"] == "pypi" and pkg["identifier"] == _pyproject()["project"]["name"]
    assert pkg["transport"] == {"type": "stdio"}
    # `uvx chunktuner` runs the console script named after the package, with the mcp extra's pin.
    assert _pyproject()["project"]["scripts"]["chunktuner"] == "chunktuner.mcp.server:run"
    (with_arg,) = pkg["runtimeArguments"]
    assert with_arg["name"] == "--with"
    assert with_arg["value"] == _pyproject()["project"]["optional-dependencies"]["mcp"][0]
    env = {e["name"]: e for e in pkg["environmentVariables"]}
    assert env["CHUNK_TUNER_BASE_DIR"]["isRequired"] is True
    assert env["CHUNKTUNER_API_KEY"]["isSecret"] is True
    # The registry verifies PyPI ownership through this line in the README / PyPI description.
    assert re.search(rf"mcp-name: {re.escape(NAME)}(\s|-->)", (ROOT / "README.md").read_text())


def test_manifest_matches_server() -> None:
    man = json.loads(MANIFEST.read_text())
    assert man["manifest_version"] == "0.4"  # first version with server.type "uv"
    assert man["server"]["type"] == "uv"
    assert (MANIFEST.parent / man["server"]["entry_point"]).is_file()
    env = man["server"]["mcp_config"]["env"]
    assert env["CHUNK_TUNER_BASE_DIR"] == "${user_config.base_dir}"
    assert man["user_config"]["base_dir"] == {
        **man["user_config"]["base_dir"],
        "type": "directory",
        "required": True,
    }
    assert man["user_config"]["api_key"]["sensitive"] is True
    for value in env.values():
        key = value.removeprefix("${user_config.").removesuffix("}")
        assert key in man["user_config"]
    server_env = {
        e["name"]
        for e in json.loads(SERVER_JSON.read_text())["packages"][0]["environmentVariables"]
    }
    assert set(env) == server_env
    assert {t["name"] for t in man["tools"]} == {
        "list_strategies",
        "preview_chunks",
        "evaluate_chunking",
        "recommend_config",
    }
    assert {p["name"] for p in man["prompts"]} == {
        "explain_chunking_results",
        "design_eval_questions",
    }


def test_manifest_tools_and_prompts_match_live_server() -> None:
    pytest.importorskip("mcp.server.mcpserver")
    import asyncio

    from mcp import Client

    from chunktuner.mcp.server import create_mcp_app

    async def listed() -> tuple[set[str], set[str]]:
        async with Client(create_mcp_app()) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            prompts = {p.name for p in (await c.list_prompts()).prompts}
            return tools, prompts

    tools, prompts = asyncio.run(listed())
    man = json.loads(MANIFEST.read_text())
    assert {t["name"] for t in man["tools"]} == tools
    assert {p["name"] for p in man["prompts"]} == prompts


def test_sync_mcp_versions(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sync_mcp_versions", ROOT / "scripts" / "sync_mcp_versions.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for src in (SERVER_JSON, MANIFEST, BUNDLE):
        dst = tmp_path / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    mod.sync("9.8.7", root=tmp_path)
    server = json.loads((tmp_path / "server.json").read_text())
    assert server["version"] == "9.8.7" and server["packages"][0]["version"] == "9.8.7"
    assert json.loads((tmp_path / MANIFEST.relative_to(ROOT)).read_text())["version"] == "9.8.7"
    bundle = tomllib.loads((tmp_path / BUNDLE.relative_to(ROOT)).read_text())["project"]
    assert bundle["version"] == "9.8.7"
    assert bundle["dependencies"] == ["chunktuner[mcp]==9.8.7"]
