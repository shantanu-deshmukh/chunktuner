"""`--embedding-mode` CLI flag and its `.autochunk.yaml` key (D12).

Precedence: explicit CLI flag > key written in the yaml > independent.
Dummy embeddings or a fake sentence-transformers module only; no API calls, no model downloads.
"""

import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from chunktuner.cli import app
from chunktuner.config import WorkspaceConfig
from chunktuner.eval.evaluator import Evaluator

try:
    # Click < 8.2 mixes stderr into stdout unless told otherwise.
    runner = CliRunner(mix_stderr=False)
except TypeError:
    # Click >= 8.2 removed `mix_stderr`; stdout and stderr are always separate.
    runner = CliRunner()

EVAL_CMDS = ["evaluate", "compare", "recommend"]
ALL_CMDS = [*EVAL_CMDS, "estimate"]


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI colours; Rich colours Typer's error box when it detects CI."""
    return _ANSI.sub("", text)


def _write_docs(corpus: Path, n: int, sentences: int = 60) -> None:
    corpus.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        body = " ".join(f"Sentence {j} about topic {i}." for j in range(sentences))
        (corpus / f"doc{i:02d}.txt").write_text(body, encoding="utf-8")


def _cfg(tmp_path: Path, **keys: object) -> Path:
    cfg = tmp_path / ".autochunk.yaml"
    keys.setdefault("cache_dir", str(tmp_path / "cache"))
    cfg.write_text(yaml.safe_dump(keys), encoding="utf-8")
    return cfg


def _run(*args: str, input: str | None = None):  # type: ignore[no-untyped-def]
    argv = list(args) if args[0] == "estimate" else [*args, "--no-cache"]
    return runner.invoke(app, argv, input=input)


@pytest.fixture
def ev_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record ``embedding_mode`` and ``retrieval_mode`` of every `Evaluator` built."""
    calls: list[dict] = []
    real = Evaluator.__init__

    def wrapped(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        real(self, *args, **kwargs)
        calls.append({"embedding_mode": self.embedding_mode, "mode": self.retrieval_mode})

    monkeypatch.setattr(Evaluator, "__init__", wrapped)
    return calls


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    c = tmp_path / "c"
    _write_docs(c, 2)
    return c


class _FakeSentenceTransformer:
    """Stands in for `sentence_transformers.SentenceTransformer` (no download)."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts])


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)


# ---------------------------------------------------------------------------
# Flag validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", ALL_CMDS)
def test_embedding_mode_rejects_unknown(tmp_path: Path, corpus: Path, cmd: str) -> None:
    res = _run(cmd, str(corpus), "--config", str(_cfg(tmp_path)), "--embedding-mode", "joint")
    assert res.exit_code == 2
    assert "--embedding-mode" in _plain(res.stderr)


@pytest.mark.parametrize("cmd", EVAL_CMDS)
@pytest.mark.parametrize("spec", ["local:", "local", "local:  "])
def test_embedding_model_local_without_id(
    tmp_path: Path, corpus: Path, ev_spy: list[dict], cmd: str, spec: str
) -> None:
    res = _run(
        cmd,
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--strategies",
        "fixed_tokens",
        "--embedding-model",
        spec,
    )
    assert res.exit_code == 2
    assert "model id" in res.stderr
    assert ev_spy == []


def test_invalid_yaml_embedding_mode_is_clean_error(tmp_path: Path, corpus: Path) -> None:
    cfg = _cfg(tmp_path, embedding_mode="joint")
    for cmd in ("estimate", "evaluate"):
        res = _run(cmd, str(corpus), "--config", str(cfg))
        assert res.exit_code == 2
        assert "Error: invalid" in res.stderr and "embedding_mode" in res.stderr
        assert isinstance(res.exception, SystemExit)


def test_invalid_yaml_embedding_model_is_clean_error(tmp_path: Path, corpus: Path) -> None:
    res = _run("evaluate", str(corpus), "--config", str(_cfg(tmp_path, embedding_model="local:")))
    assert res.exit_code == 2
    assert "Error: invalid" in res.stderr and "embedding_model" in res.stderr


def test_workspace_config_embedding_fields() -> None:
    assert WorkspaceConfig().embedding_mode == "independent"
    assert WorkspaceConfig().embedding_model is None
    assert WorkspaceConfig(embedding_model=" local:a/b ").embedding_model == "local:a/b"
    with pytest.raises(ValidationError):
        WorkspaceConfig(embedding_mode="joint")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WorkspaceConfig(embedding_model="local")


# ---------------------------------------------------------------------------
# Precedence: flag > yaml > default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_embedding_mode_default_independent(
    tmp_path: Path, corpus: Path, ev_spy: list[dict], cmd: str
) -> None:
    res = _run(cmd, str(corpus), "--config", str(_cfg(tmp_path)), "--strategies", "fixed_tokens")
    assert res.exit_code == 0, res.output
    assert ev_spy == [{"embedding_mode": "independent", "mode": "dense"}]


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_embedding_mode_yaml_honoured(
    tmp_path: Path, corpus: Path, ev_spy: list[dict], cmd: str
) -> None:
    cfg = _cfg(tmp_path, embedding_mode="contextualized")
    res = _run(cmd, str(corpus), "--config", str(cfg), "--strategies", "fixed_tokens")
    assert res.exit_code == 0, res.output
    assert ev_spy == [{"embedding_mode": "contextualized", "mode": "dense"}]


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_embedding_mode_flag_beats_yaml(
    tmp_path: Path, corpus: Path, ev_spy: list[dict], cmd: str
) -> None:
    cfg = _cfg(tmp_path, embedding_mode="contextualized")
    res = _run(
        cmd,
        str(corpus),
        "--config",
        str(cfg),
        "--strategies",
        "fixed_tokens",
        "--embedding-mode",
        "independent",
    )
    assert res.exit_code == 0, res.output
    assert ev_spy == [{"embedding_mode": "independent", "mode": "dense"}]


def test_evaluate_contextualized_json_records_mode(tmp_path: Path, corpus: Path) -> None:
    res = _run(
        "evaluate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--strategies",
        "fixed_tokens",
        "--embedding-mode",
        "contextualized",
        "--output-format",
        "json",
    )
    assert res.exit_code == 0, res.output
    rows = json.loads(res.stdout)
    assert rows and all(r["metrics"]["embedding_mode"] == "contextualized" for r in rows)


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_explicit_independent_output_unchanged(tmp_path: Path, corpus: Path, cmd: str) -> None:
    cfg = str(_cfg(tmp_path))
    base = _run(cmd, str(corpus), "--config", cfg, "--strategies", "fixed_tokens")
    flag = _run(
        cmd,
        str(corpus),
        "--config",
        cfg,
        "--strategies",
        "fixed_tokens",
        "--embedding-mode",
        "independent",
    )
    assert base.exit_code == flag.exit_code == 0

    def stable(out: str) -> list[str]:  # drop wall-clock timings (latency_ms etc.)
        return [line for line in out.splitlines() if "_ms" not in line]

    assert stable(base.stdout) == stable(flag.stdout)


# ---------------------------------------------------------------------------
# Conflict with bm25 (checked after flag / yaml resolution)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", ALL_CMDS)
@pytest.mark.parametrize(
    ("yaml_keys", "flags"),
    [
        ({"embedding_mode": "contextualized"}, ["--retrieval-mode", "bm25"]),
        ({"retrieval_mode": "bm25"}, ["--embedding-mode", "contextualized"]),
        ({}, ["--retrieval-mode", "bm25", "--embedding-mode", "contextualized"]),
    ],
)
def test_contextualized_bm25_conflict_exits_2(
    tmp_path: Path,
    corpus: Path,
    ev_spy: list[dict],
    cmd: str,
    yaml_keys: dict,
    flags: list[str],
) -> None:
    cfg = str(_cfg(tmp_path, **yaml_keys))
    res = _run(cmd, str(corpus), "--config", cfg, "--strategies", "fixed_tokens", *flags)
    assert res.exit_code == 2
    assert "contextualized" in res.stderr and "bm25" in res.stderr
    assert isinstance(res.exception, SystemExit)
    assert ev_spy == []


# ---------------------------------------------------------------------------
# local:<hf-id> models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["independent", "contextualized"])
def test_local_model_missing_extra_exits_1(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import -> ImportError
    res = _run(
        "evaluate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--embedding-model",
        "local:some/model",
        "--embedding-mode",
        mode,
    )
    assert res.exit_code == 1
    assert "late" in res.stderr and "extra" in res.stderr
    assert isinstance(res.exception, SystemExit)


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_local_model_skips_api_confirm_and_token_cap(
    tmp_path: Path, corpus: Path, fake_st: None, ev_spy: list[dict], cmd: str
) -> None:
    # No --yes and no input: a confirm prompt would abort. A tiny cap would exit 1.
    cfg = _cfg(tmp_path, embedding_model="local:some/model", max_tokens_per_run=1)
    res = _run(cmd, str(corpus), "--config", str(cfg), "--strategies", "fixed_tokens")
    assert res.exit_code == 0, res.output
    assert "external APIs" not in res.stdout + res.stderr
    assert "max_tokens_per_run" not in res.stderr
    assert ev_spy == [{"embedding_mode": "independent", "mode": "dense"}]


def test_litellm_model_still_confirms(tmp_path: Path, corpus: Path, ev_spy: list[dict]) -> None:
    res = _run(
        "evaluate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--embedding-model",
        "fake/embed-model",
        input="n\n",
    )
    assert res.exit_code == 1
    assert "external APIs" in res.stdout
    assert ev_spy == []


# ---------------------------------------------------------------------------
# estimate
# ---------------------------------------------------------------------------

_ESTIMATE_PREFIXES = (
    "Total embedding tokens (est.):",
    "Embedding cost (USD est.):",
    "LLM dataset cost (USD est.):",
    "Wall time (min est.):",
    "Strategy-config combinations:",
)


def _lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.strip()]


def test_estimate_default_output_unchanged(tmp_path: Path, corpus: Path) -> None:
    cfg = str(_cfg(tmp_path))
    res = _run("estimate", str(corpus), "--config", cfg)
    assert res.exit_code == 0, res.output
    lines = _lines(res.stdout)
    assert len(lines) == len(_ESTIMATE_PREFIXES)
    assert all(line.startswith(p) for line, p in zip(lines, _ESTIMATE_PREFIXES, strict=True))
    explicit = _run("estimate", str(corpus), "--config", cfg, "--embedding-mode", "independent")
    assert explicit.stdout == res.stdout


def test_estimate_contextualized_note(tmp_path: Path, corpus: Path) -> None:
    cfg = str(_cfg(tmp_path))
    base = _run("estimate", str(corpus), "--config", cfg)
    res = _run("estimate", str(corpus), "--config", cfg, "--embedding-mode", "contextualized")
    assert res.exit_code == 0, res.output
    notes = [line for line in res.stdout.splitlines() if line.startswith("Embedding mode")]
    assert len(notes) == 1 and "embedded together" in notes[0]
    assert _lines(res.stdout)[: len(_ESTIMATE_PREFIXES)] == _lines(base.stdout)
    js = _run(
        "estimate",
        str(corpus),
        "--config",
        cfg,
        "--embedding-mode",
        "contextualized",
        "--output-format",
        "json",
    )
    assert js.exit_code == 0, js.output
    json.loads(js.stdout)  # note goes to stderr in json mode
    assert "Embedding mode contextualized" in js.stderr


def test_estimate_local_model_zero_cost(tmp_path: Path, corpus: Path) -> None:
    cfg = str(_cfg(tmp_path, embedding_model="text-embedding-3-small"))
    paid = _run("estimate", str(corpus), "--config", cfg)
    assert "Embedding cost (USD est.): 0.0\n" not in paid.stdout
    cfg = str(_cfg(tmp_path, embedding_model="local:some/model"))
    res = _run("estimate", str(corpus), "--config", cfg)
    assert res.exit_code == 0, res.output
    assert "Embedding cost (USD est.): 0.0" in res.stdout
    assert "Embedding model local:some/model: runs locally, no API cost." in res.stdout
    js = _run("estimate", str(corpus), "--config", cfg, "--output-format", "yaml")
    assert yaml.safe_load(js.stdout)["embedding_cost_usd"] == 0.0
    assert "runs locally" in js.stderr
