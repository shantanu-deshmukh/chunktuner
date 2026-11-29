"""``chunktuner --help`` / ``chunk-tune-mcp --help``: usage on stdout, no server start."""

import pytest

from chunktuner.mcp import server


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_and_exits_zero(
    flag: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(server, "_mcp_available", lambda: True)
    monkeypatch.setattr(server.sys, "argv", ["chunktuner", flag])

    def _no_start() -> None:
        raise AssertionError("server must not start with --help")

    monkeypatch.setattr(server, "create_mcp_app", _no_start)
    with pytest.raises(SystemExit) as exc:
        server.run()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    for needle in (
        "stdio",
        "chunk-tune-mcp",
        "CHUNK_TUNER_BASE_DIR",
        "CHUNK_TUNER_ALLOW_URLS",
        "CHUNKTUNER_LLM_MODEL",
        "https://shantanu-deshmukh.github.io/chunktuner/mcp_setup/",
    ):
        assert needle in captured.out


def test_help_without_mcp_exits_one_with_install_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(server, "_mcp_available", lambda: False)
    monkeypatch.setattr(server.sys, "argv", ["chunktuner", "--help"])
    with pytest.raises(SystemExit) as exc:
        server.run()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == server.MCP_MISSING


def test_usage_lists_env_vars_from_server_json() -> None:
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parents[2] / "server.json").read_text())
    for pkg in data["packages"]:
        for env in pkg.get("environmentVariables", []):
            assert env["name"] in server.USAGE
