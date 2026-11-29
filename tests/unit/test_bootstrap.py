"""``build_full_registry`` must only register strategies whose optional deps are importable."""

import sys

import pytest

from chunktuner.chunking.bootstrap import build_full_registry
from chunktuner.eval.embeddings import DummyEmbeddingFunction
from chunktuner.eval.evaluator import Evaluator
from chunktuner.eval.score_calculator import ScoreCalculator
from chunktuner.models import Document
from chunktuner.tuner.auto_tuner import AutoTuner


@pytest.fixture
def no_semchunk(monkeypatch: pytest.MonkeyPatch) -> None:
    # A ``None`` entry in sys.modules makes ``import semchunk`` raise ImportError.
    monkeypatch.setitem(sys.modules, "semchunk", None)


@pytest.mark.usefixtures("no_semchunk")
def test_semantic_not_registered_without_semchunk() -> None:
    reg = build_full_registry()
    assert "semantic" not in reg.names()
    assert "fixed_tokens" in reg.names()


@pytest.mark.usefixtures("no_semchunk")
def test_recommend_default_strategies_without_semchunk() -> None:
    # The LLM-backed ``agentic`` strategy is explicit-only, so the full registry runs offline.
    tuner = AutoTuner(
        build_full_registry(), Evaluator(DummyEmbeddingFunction()), ScoreCalculator("rag_qa")
    )
    para = "Chunking splits documents into retrievable pieces. " * 20
    doc = Document(id="t1", content=f"{para}\n\n{para}", content_type="text")
    rec = tuner.recommend([doc], "rag_qa", content_type="text")
    assert rec.ranked
    assert all(r.strategy_name != "semantic" for r in rec.ranked)


@pytest.mark.usefixtures("no_semchunk")
def test_markdown_semantic_not_registered_without_semchunk() -> None:
    names = build_full_registry().names()
    assert "semantic" not in names
    assert "markdown_semantic" not in names


def test_build_full_registry_passes_llm_settings_to_agentic() -> None:
    reg = build_full_registry(
        llm_model="x/model", llm_api_base="http://llm.local", llm_api_key="sk-test"
    )
    strat = reg.get("agentic")
    assert strat.model == "x/model"
    assert strat._provider_kwargs() == {"api_base": "http://llm.local", "api_key": "sk-test"}
    assert strat.default_param_grid()[0]["model"] == "x/model"


def test_registry_for_shares_default_registry_only_without_llm_settings() -> None:
    from chunktuner.chunking import default_registry
    from chunktuner.cli.common import registry_for
    from chunktuner.config import WorkspaceConfig

    ws = WorkspaceConfig()
    assert registry_for(ws) is default_registry
    before = default_registry.get("agentic")
    fresh = registry_for(ws, llm_model="x/model", llm_api_base="http://llm.local")
    assert fresh is not default_registry
    assert fresh.get("agentic").model == "x/model"
    assert fresh.get("agentic").api_base == "http://llm.local"
    assert default_registry.get("agentic") is before
    assert before.model is None and before.api_base is None


def test_default_registry_includes_agentic_in_fresh_interpreter() -> None:
    # Regression: an import cycle (chunking.agentic -> config -> eval -> config) made the
    # module-level ``default_registry`` silently skip ``agentic``.
    import subprocess

    code = (
        "from chunktuner.chunking import default_registry; "
        "assert 'agentic' in default_registry.names(), default_registry.names()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
