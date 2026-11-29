"""MCP entrypoint: ``chunk-tune-mcp`` (stdio), built on the MCP Python SDK v2 ``MCPServer``."""

import logging
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

_INSTRUCTIONS = (
    "chunktuner benchmarks chunking strategies for RAG and recommends a configuration. "
    "Local paths must be under the server's CHUNK_TUNER_BASE_DIR. Call evaluate_chunking with "
    "dry_run=true before runs that may call paid models. Read the `warnings` list in responses."
)


def _package_version() -> str:
    try:
        return version("chunktuner")
    except PackageNotFoundError:  # pragma: no cover
        return ""


def create_mcp_app() -> "MCPServer":
    """Build the MCP server (tools, resources, prompts). Used by stdio ``run()`` and tests."""
    from mcp.server.mcpserver import MCPServer

    from chunktuner.mcp.prompts import register_prompts
    from chunktuner.mcp.resources import register_resources
    from chunktuner.mcp.tools import register_tools

    mcp = MCPServer("chunktuner", version=_package_version(), instructions=_INSTRUCTIONS)
    register_tools(mcp)
    register_resources(mcp)
    register_prompts(mcp)
    return mcp


MCP_MISSING = (
    "chunktuner's MCP server needs the 'mcp' extra (mcp>=2.3,<3). Install it with "
    "`pip install 'chunktuner[mcp]'`, or run `uvx --from 'chunktuner[mcp]' chunk-tune-mcp` "
    "(or `uvx --with 'mcp[cli]>=2.3,<3' chunktuner`)."
)


def _mcp_available() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("mcp.server.mcpserver") is not None
    except ModuleNotFoundError:  # ``mcp`` itself is missing
        return False


USAGE = """\
chunktuner MCP server: benchmarks RAG chunking strategies and recommends a config.

Usage: chunktuner [-h | --help]
       chunk-tune-mcp [-h | --help]

Speaks MCP (JSON-RPC) over stdio; start it from an MCP client, not by hand.
The `chunk-tune` command is the CLI.

Environment variables:
  CHUNK_TUNER_BASE_DIR          corpus root (default: the server's working directory);
                                every local path a tool receives must be under it
  CHUNK_TUNER_ALLOW_URLS        set to 1 to let tools fetch public http(s) URLs
  CHUNKTUNER_LLM_MODEL          LiteLLM model for datasets, generation metrics, agentic
  CHUNKTUNER_API_BASE           optional OpenAI-compatible endpoint for LiteLLM
  CHUNKTUNER_API_KEY            optional API key for CHUNKTUNER_API_BASE
  CHUNKTUNER_MAX_PREVIEW_CHARS  max inline `text` length for preview_chunks (default 500000)

Embeddings and generated datasets are cached in ~/.cache/chunktuner.

Docs: https://shantanu-deshmukh.github.io/chunktuner/mcp_setup/
"""


def run() -> None:
    """Run the MCP server on stdio. Never write to stdout (JSON-RPC channel).

    Entry point of both ``chunk-tune-mcp`` and ``chunktuner``. Exits 1 with an install hint on
    stderr when mcp 2.x is not installed (mcp 1.x has no ``mcp.server.mcpserver``). With
    ``-h``/``--help`` it prints usage to stdout and exits 0 instead of starting the server.
    """
    if not _mcp_available():
        print(MCP_MISSING, file=sys.stderr)
        raise SystemExit(1)
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(USAGE, end="")
        raise SystemExit(0)
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s %(message)s",
    )
    create_mcp_app().run()


if __name__ == "__main__":
    run()
