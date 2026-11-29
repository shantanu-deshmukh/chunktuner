"""`--generation-metrics` on evaluate / compare / recommend / estimate (D13).

Precedence: explicit CLI flag > ``generation_metrics`` in the yaml > off. The answer LLM
(``litellm.completion``) and the RAGAS bridge are monkeypatched: no network, no real RAGAS.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from chunktuner.cli import app
from chunktuner.eval import ragas_bridge
from chunktuner.eval.evaluator import Evaluator

try:
    # Click < 8.2 mixes stderr into stdout unless told otherwise.
    runner = CliRunner(mix_stderr=False)
except TypeError:
    # Click >= 8.2 removed `mix_stderr`; stdout and stderr are always separate.
    runner = CliRunner()

EVAL_CMDS = ["evaluate", "compare", "recommend"]
FAITHFULNESS = 0.875
RELEVANCY = 0.625

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI colours; Rich colours its output when it detects CI."""
    return _ANSI.sub("", text)


def _cfg(tmp_path: Path, **keys: object) -> Path:
    cfg = tmp_path / ".autochunk.yaml"
    keys.setdefault("cache_dir", str(tmp_path / "cache"))
    cfg.write_text(yaml.safe_dump(keys), encoding="utf-8")
    return cfg


def _run(*args: str, input: str | None = None):  # type: ignore[no-untyped-def]
    argv = list(args) if args[0] == "estimate" else [*args, "--no-cache"]
    if args[0] == "compare" and "--strategies" not in argv:
        argv += ["--strategies", "fixed_tokens,recursive_character"]
    return runner.invoke(app, argv, input=input)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    c = tmp_path / "c"
    c.mkdir()
    for i in range(2):
        body = " ".join(f"Sentence {j} about topic {i}." for j in range(60))
        (c / f"doc{i:02d}.txt").write_text(body, encoding="utf-8")
    return c


@pytest.fixture
def dataset(tmp_path: Path, corpus: Path) -> Path:
    """A real (user-provided) dataset: one question per doc with a valid answer span."""
    queries = []
    for i in range(2):
        text = (corpus / f"doc{i:02d}.txt").read_text(encoding="utf-8")
        answer = f"Sentence 7 about topic {i}."
        start = text.index(answer)
        queries.append(
            {
                "id": f"q{i}",
                "question": f"What does sentence 7 say about topic {i}?",
                "document_id": f"doc{i:02d}.txt",
                "answer_spans": [[start, start + len(answer)]],
                "reference_answer": answer,
            }
        )
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    return p


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Patch RAGAS availability, the answer LLM and the bridge; count calls."""
    import litellm

    calls = {"completion": 0, "compute": 0}

    def completion(**kwargs):  # type: ignore[no-untyped-def]
        calls["completion"] += 1
        msg = SimpleNamespace(content="A short answer.")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    def compute(self, questions, contexts, answers, query_ids=None):  # type: ignore[no-untyped-def]
        calls["compute"] += 1
        return {"faithfulness": FAITHFULNESS, "answer_relevancy": RELEVANCY}

    monkeypatch.setattr(ragas_bridge, "ragas_installed", lambda: True)
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(ragas_bridge.RagasBridge, "compute", compute)
    return calls


@pytest.fixture
def ev_spy(monkeypatch: pytest.MonkeyPatch) -> list[Evaluator]:
    """Every `Evaluator` built (``enable_generation_metrics`` is read after the run)."""
    built: list[Evaluator] = []
    real = Evaluator.__init__

    def wrapped(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        real(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(Evaluator, "__init__", wrapped)
    return built


def _shows_metrics(cmd: str, stdout: str) -> bool:
    out = _plain(stdout)
    if cmd == "evaluate":
        return f"faithfulness={FAITHFULNESS:.3f} answer_relevancy={RELEVANCY:.3f}" in out
    if cmd == "compare":
        # Rich truncates the headers at the runner's 80 columns ("faithful…").
        return "faithful" in out and str(FAITHFULNESS) in out and str(RELEVANCY) in out
    return "Generation metrics (best): faithfulness=" in out


def _mentions_metrics(cmd: str, stdout: str) -> bool:
    out = _plain(stdout)
    if cmd == "recommend":
        # The best-config JSON always lists the (null) metric fields.
        return "Generation metrics" in out
    return "faithful" in out or "answer_re" in out


# ---------------------------------------------------------------------------
# Precedence and default output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", EVAL_CMDS)
@pytest.mark.parametrize(
    ("yaml_keys", "flag", "expected"),
    [
        ({}, None, False),
        ({}, "--generation-metrics", True),
        ({"generation_metrics": True}, None, True),
        ({"generation_metrics": True}, "--no-generation-metrics", False),
        ({"generation_metrics": False}, "--generation-metrics", True),
    ],
)
def test_precedence_flag_over_yaml_over_default(
    tmp_path: Path,
    corpus: Path,
    dataset: Path,
    fake_llm: dict,
    ev_spy: list[Evaluator],
    cmd: str,
    yaml_keys: dict,
    flag: str | None,
    expected: bool,
) -> None:
    args = [cmd, str(corpus), "--config", str(_cfg(tmp_path, **yaml_keys))]
    args += ["--dataset", str(dataset), "--yes"]
    if flag:
        args.append(flag)
    res = _run(*args)
    assert res.exit_code == 0, res.output
    assert ev_spy and all(ev.enable_generation_metrics is expected for ev in ev_spy)
    assert _shows_metrics(cmd, res.stdout) is expected
    assert (fake_llm["compute"] > 0) is expected
    if not expected:
        assert not _mentions_metrics(cmd, res.stdout)
        assert fake_llm["completion"] == 0


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_default_output_has_no_generation_columns(
    tmp_path: Path, corpus: Path, dataset: Path, cmd: str
) -> None:
    cfg = str(_cfg(tmp_path))
    base = [cmd, str(corpus), "--config", cfg, "--dataset", str(dataset)]
    default = _run(*base)
    explicit_off = _run(*base, "--no-generation-metrics")
    assert default.exit_code == 0, default.output
    assert not _mentions_metrics(cmd, default.stdout)
    if cmd != "recommend":  # recommend prints wall-clock latency
        assert default.stdout == explicit_off.stdout


def test_json_output_carries_metrics(
    tmp_path: Path, corpus: Path, dataset: Path, fake_llm: dict
) -> None:
    res = _run(
        "evaluate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--dataset",
        str(dataset),
        "--generation-metrics",
        "--yes",
        "--output-format",
        "json",
    )
    assert res.exit_code == 0, res.output
    rows = json.loads(res.stdout)
    assert all(r["metrics"]["faithfulness"] == FAITHFULNESS for r in rows)
    assert all(r["metrics"]["answer_relevancy"] == RELEVANCY for r in rows)


# ---------------------------------------------------------------------------
# Confirmation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_aborts_without_yes(
    tmp_path: Path,
    corpus: Path,
    dataset: Path,
    fake_llm: dict,
    ev_spy: list[Evaluator],
    cmd: str,
) -> None:
    res = _run(
        cmd,
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--dataset",
        str(dataset),
        "--generation-metrics",
        input="n\n",
    )
    assert res.exit_code == 1
    out = _plain(res.output)
    assert "Generation metrics call LLM" in out
    assert "2 queries x" in out and "calls" in out and "tokens" in out and "$" in out
    assert fake_llm == {"completion": 0, "compute": 0}
    if cmd != "recommend":
        assert ev_spy == []  # aborted before the evaluator is built


def test_confirm_yes_runs(tmp_path: Path, corpus: Path, dataset: Path, fake_llm: dict) -> None:
    res = _run(
        "compare",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--dataset",
        str(dataset),
        "--generation-metrics",
        input="y\n",
    )
    assert res.exit_code == 0, res.output
    assert _shows_metrics("compare", res.stdout)
    # 2 strategies x 2 queries answered.
    assert fake_llm["completion"] == 4


def test_confirm_counts_configs(
    tmp_path: Path, corpus: Path, dataset: Path, fake_llm: dict
) -> None:
    from chunktuner.eval.cost_estimator import estimate_generation_metrics

    res = _run(
        "evaluate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path, llm_model="gpt-4o-mini")),
        "--dataset",
        str(dataset),
        "--strategies",
        "fixed_tokens",
        "--generation-metrics",
        input="n\n",
    )
    calls, tokens, _usd = estimate_generation_metrics(2, 9, "gpt-4o-mini")
    out = _plain(res.output)
    assert "2 queries x 9 configs" in out
    assert f"~{calls} calls, ~{tokens} tokens" in out


# ---------------------------------------------------------------------------
# Trivial dataset / missing RAGAS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_trivial_dataset_warns_without_prompt(
    tmp_path: Path, corpus: Path, fake_llm: dict, ev_spy: list[Evaluator], cmd: str
) -> None:
    res = _run(cmd, str(corpus), "--config", str(_cfg(tmp_path)), "--generation-metrics")
    assert res.exit_code == 0, res.output
    assert "Generation metrics skipped" in _plain(res.stderr)
    assert "Continue?" not in _plain(res.output)
    assert all(ev.enable_generation_metrics is False for ev in ev_spy)
    assert not _mentions_metrics(cmd, res.stdout)
    assert fake_llm == {"completion": 0, "compute": 0}


@pytest.mark.parametrize("cmd", EVAL_CMDS)
def test_missing_ragas_exits_with_hint(
    tmp_path: Path,
    corpus: Path,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    ev_spy: list[Evaluator],
    cmd: str,
) -> None:
    monkeypatch.setattr(ragas_bridge, "ragas_installed", lambda: False)
    cfg = str(_cfg(tmp_path, generation_metrics=True))
    res = _run(cmd, str(corpus), "--config", cfg, "--dataset", str(dataset), "--yes")
    assert res.exit_code == 1
    assert "uv add 'chunktuner[ragas]'" in _plain(res.stderr)
    assert ev_spy == []


def test_missing_ragas_ignored_when_off(
    tmp_path: Path, corpus: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ragas_bridge, "ragas_installed", lambda: False)
    res = _run("evaluate", str(corpus), "--config", str(_cfg(tmp_path)))
    assert res.exit_code == 0, res.output


# ---------------------------------------------------------------------------
# estimate
# ---------------------------------------------------------------------------

_GEN_PREFIXES = (
    "Generation metrics LLM calls (est.):",
    "Generation metrics tokens (est., ",
    "Generation metrics cost (USD est.):",
)


@pytest.mark.parametrize(
    ("yaml_keys", "flag"),
    [({}, True), ({"generation_metrics": True}, False)],
)
def test_estimate_generation_metrics_lines(
    tmp_path: Path, corpus: Path, yaml_keys: dict, flag: bool
) -> None:
    cfg = str(_cfg(tmp_path, llm_model="gpt-4o-mini", **yaml_keys))
    args = ["estimate", str(corpus), "--config", cfg]
    if flag:
        args.append("--generation-metrics")
    res = _run(*args)
    assert res.exit_code == 0, res.output
    lines = res.stdout.splitlines()
    for prefix in _GEN_PREFIXES:
        assert sum(line.startswith(prefix) for line in lines) == 1, res.stdout
    assert "Generation metrics tokens (est., gpt-4o-mini):" in res.stdout
    assert "answer_relevancy also embeds ~4 short texts per query" in res.stdout


def test_estimate_generation_metrics_json(tmp_path: Path, corpus: Path) -> None:
    res = _run(
        "estimate",
        str(corpus),
        "--config",
        str(_cfg(tmp_path)),
        "--generation-metrics",
        "--llm-model",
        "gpt-4o-mini",
        "--output-format",
        "json",
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["generation_model"] == "gpt-4o-mini"
    assert data["generation_llm_calls"] > 0
    assert data["generation_tokens"] > 0


def test_estimate_default_has_no_generation_lines(tmp_path: Path, corpus: Path) -> None:
    res = _run("estimate", str(corpus), "--config", str(_cfg(tmp_path)))
    assert res.exit_code == 0, res.output
    assert "Generation metrics" not in res.stdout
    assert (
        "generation_"
        not in _run(
            "estimate", str(corpus), "--config", str(_cfg(tmp_path)), "--output-format", "json"
        ).stdout
    )


def test_estimate_no_generation_metrics_overrides_yaml(tmp_path: Path, corpus: Path) -> None:
    cfg = str(_cfg(tmp_path, llm_model="gpt-4o-mini", generation_metrics=True))
    res = _run("estimate", str(corpus), "--config", cfg, "--no-generation-metrics")
    assert res.exit_code == 0, res.output
    assert "Generation metrics" not in _plain(res.stdout)
    as_json = _run(
        "estimate",
        str(corpus),
        "--config",
        cfg,
        "--no-generation-metrics",
        "--output-format",
        "json",
    )
    assert as_json.exit_code == 0, as_json.output
    assert "generation_" not in as_json.stdout
    # Same yaml without the flag: the yaml key turns the estimate on.
    on = _run("estimate", str(corpus), "--config", cfg)
    assert on.exit_code == 0, on.output
    assert "Generation metrics tokens (est., gpt-4o-mini):" in _plain(on.stdout)
