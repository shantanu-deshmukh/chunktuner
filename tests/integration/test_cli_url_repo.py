"""CLI URL and ``--repo`` inputs (D10).

``URLIngestor.ingest_url`` is monkeypatched to a synthetic `Document` (no network); runs use
dummy embeddings (no ``--embedding-model``) and never call external APIs.
"""

import json
import re
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from chunktuner.cli import app
from chunktuner.ingestion.repo_ingestor import RepoIngestor
from chunktuner.ingestion.url_ingestor import URLGuardError, URLIngestor
from chunktuner.models import Document

try:
    # Click < 8.2 mixes stderr into stdout unless told otherwise.
    runner = CliRunner(mix_stderr=False)
except TypeError:
    # Click >= 8.2 removed `mix_stderr`; stdout and stderr are always separate.
    runner = CliRunner()

URL = "https://docs.example.com/guide.html"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI colours; Rich colours Typer's error box when it detects CI."""
    return _ANSI.sub("", text)


_BODY = "\n\n".join(
    " ".join(f"Sentence {j} of section {i} about chunking." for j in range(30)) for i in range(6)
)


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    p = tmp_path / ".autochunk.yaml"
    p.write_text(yaml.safe_dump({"cache_dir": str(tmp_path / "cache")}), encoding="utf-8")
    return p


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the network fetch with a synthetic html Document; records fetched URLs."""
    calls: list[str] = []

    def fake(self: URLIngestor, url: str, *, timeout: float = 30.0) -> Document:
        calls.append(url)
        return Document(id="url-doc", content=_BODY, content_type="html", source_url=url)

    monkeypatch.setattr(URLIngestor, "ingest_url", fake)
    return calls


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "src").mkdir(parents=True)
    (r / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n" * 20)
    (r / "README.md").write_text("# Repo\n\nSome prose about the repository.\n" * 10)
    (r / "node_modules" / "pkg").mkdir(parents=True)
    (r / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n")
    (r / ".git").mkdir()
    (r / ".git" / "notes.txt").write_text("git internals\n")
    (r / "bundle.min.js").write_text("var a=1;\n")
    return r


@pytest.mark.parametrize(
    "args",
    [
        ["estimate", URL],
        ["evaluate", URL, "--no-cache", "--strategies", "fixed_tokens"],
        ["recommend", URL, "--no-cache", "--no-baseline", "--strategies", "fixed_tokens"],
    ],
)
def test_url_input_eval_commands(args: list[str], cfg: Path, fetched: list[str]) -> None:
    res = runner.invoke(app, [*args, "--config", str(cfg), "--output-format", "json"])
    assert res.exit_code == 0, res.stderr
    assert fetched == [URL]
    assert json.loads(res.stdout)


def test_url_input_compare_report(tmp_path: Path, cfg: Path, fetched: list[str]) -> None:
    report = tmp_path / "report.md"
    res = runner.invoke(
        app,
        [
            "compare",
            URL,
            "--no-cache",
            "--strategies",
            "fixed_tokens,recursive_character",
            "--report",
            str(report),
            "--config",
            str(cfg),
        ],
    )
    assert res.exit_code == 0, res.stderr
    assert fetched == [URL]
    assert f"Path: `{URL}`" in report.read_text(encoding="utf-8")
    assert "recursive_character" in _plain(res.stdout)


def test_url_input_preview_is_fetched(cfg: Path, fetched: list[str]) -> None:
    res = runner.invoke(
        app, ["preview", URL, "-s", "fixed_tokens", "--config", str(cfg), "--output-format", "json"]
    )
    assert res.exit_code == 0, res.stderr
    assert fetched == [URL]
    rows = json.loads(res.stdout)
    assert rows and rows[0]["preview"].startswith("Sentence 0 of section 0")


def test_url_input_analyze(cfg: Path, fetched: list[str]) -> None:
    res = runner.invoke(app, ["analyze", URL, "--config", str(cfg), "--output-format", "json"])
    assert res.exit_code == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["path"] == URL
    assert payload["sample_path"] == URL
    assert payload["content_type"] == "html"
    assert payload["token_count"] > 0


@pytest.mark.parametrize("cmd", ["estimate", "evaluate", "preview", "analyze"])
def test_url_fetch_error_exits_1(cmd: str, cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: URLIngestor, url: str, *, timeout: float = 30.0) -> Document:
        raise URLGuardError("Fetching 'x' returned HTTP 404")

    monkeypatch.setattr(URLIngestor, "ingest_url", boom)
    extra = ["-s", "fixed_tokens"] if cmd == "preview" else []
    res = runner.invoke(app, [cmd, URL, *extra, "--config", str(cfg)])
    assert res.exit_code == 1
    assert f"could not fetch {URL}" in _plain(res.stderr)
    assert "HTTP 404" in _plain(res.stderr)


def test_url_docling_missing_exits_1(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_docling(self: URLIngestor, url: str, *, timeout: float = 30.0) -> Document:
        raise ImportError("Install docling extra")

    monkeypatch.setattr(URLIngestor, "ingest_url", no_docling)
    res = runner.invoke(app, ["estimate", URL, "--config", str(cfg)])
    assert res.exit_code == 1
    assert "Install docling extra" in _plain(res.stderr)


def test_ssrf_guard_on_in_cli(cfg: Path) -> None:
    """Loopback literal is refused before any connection (no network)."""
    res = runner.invoke(app, ["estimate", "http://127.0.0.1:8000/doc", "--config", str(cfg)])
    assert res.exit_code == 1
    assert "SSRF guard" in _plain(res.stderr)


def test_repo_skips_vendor_dirs_and_sets_language(
    repo: Path, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[Document]] = []
    real = RepoIngestor.ingest_repo

    def spy(self: RepoIngestor, root: Path) -> list[Document]:
        docs = real(self, root)
        seen.append(docs)
        return docs

    monkeypatch.setattr(RepoIngestor, "ingest_repo", spy)
    res = runner.invoke(
        app,
        ["estimate", str(repo), "--repo", "--strategies", "code_window", "--config", str(cfg)],
    )
    assert res.exit_code == 0, res.stderr
    (docs,) = seen
    rels = sorted(d.metadata["rel_path"] for d in docs)
    assert rels == ["README.md", "src/app.py"]
    code = [d for d in docs if d.content_type == "code"]
    assert [d.language for d in code] == ["python"]
    # The markdown README is skipped (code_window supports code only).
    assert "Skipped 1 markdown file(s)" in _plain(res.stderr)


def test_repo_analyze_prefers_prose(repo: Path, cfg: Path) -> None:
    res = runner.invoke(
        app, ["analyze", str(repo), "--repo", "--config", str(cfg), "--output-format", "json"]
    )
    assert res.exit_code == 0, res.stderr
    payload = json.loads(res.stdout)
    assert Path(payload["sample_path"]).name == "README.md"
    assert payload["content_type"] == "markdown"


@pytest.mark.parametrize("cmd", ["analyze", "estimate", "compare", "evaluate", "recommend"])
def test_repo_with_url_exits_2(cmd: str, cfg: Path, fetched: list[str]) -> None:
    extra = ["--strategies", "fixed_tokens"] if cmd == "compare" else []
    res = runner.invoke(app, [cmd, URL, "--repo", *extra, "--config", str(cfg)])
    assert res.exit_code == 2
    assert "clone the repository first" in _plain(res.stderr)
    assert fetched == []


def test_repo_on_file_exits_2(repo: Path, cfg: Path) -> None:
    res = runner.invoke(app, ["estimate", str(repo / "README.md"), "--repo", "--config", str(cfg)])
    assert res.exit_code == 2
    assert "is not a directory" in _plain(res.stderr)


def _typer_exists_error(cmd: str) -> str:
    """What the installed Typer prints for a ``Path(exists=True)`` argument (the pre-D10 CLI)."""
    ref = typer.Typer()

    @ref.command(name=cmd)
    def _ref(path: Path = typer.Argument(..., exists=True)) -> None: ...  # noqa: B008

    @ref.command(name="_other")
    def _other() -> None: ...

    res = runner.invoke(ref, [cmd, "no/such/dir"], prog_name="chunk-tune")
    assert res.exit_code == 2
    return _plain(res.stderr).split("Try ", 1)[1]


@pytest.mark.parametrize("cmd", ["analyze", "estimate", "compare", "evaluate", "recommend"])
def test_missing_local_path_message_unchanged(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # short relative path: Rich's error box does not wrap it
    res = runner.invoke(app, [cmd, "no/such/dir"])
    assert res.exit_code == 2
    out = _plain(res.stderr)
    assert f"Usage: chunk-tune {cmd} [OPTIONS]" in out
    # Same error box as Typer's own ``Path(exists=True)`` check on this Typer version.
    assert out.split("Try ", 1)[1] == _typer_exists_error(cmd)


def test_dataset_document_id_matches_url(tmp_path: Path, cfg: Path, fetched: list[str]) -> None:
    ds = tmp_path / "ds.json"
    ds.write_text(
        json.dumps(
            {
                "queries": [
                    {"question": "section 1?", "document_id": URL, "answer_spans": [[0, 100]]},
                    {"question": "missing?", "document_id": "other.txt", "answer_spans": [[0, 5]]},
                ]
            }
        )
    )
    res = runner.invoke(
        app,
        [
            "evaluate",
            URL,
            "--no-cache",
            "--strategies",
            "fixed_tokens",
            "--dataset",
            str(ds),
            "--config",
            str(cfg),
            "--output-format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.stderr
    err = _plain(res.stderr)
    assert "Skipped 1 dataset queries" in err
    assert "only 1 usable queries" in err
