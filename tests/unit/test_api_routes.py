"""FastAPI route smoke tests (no external API calls)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chunktuner.api.app import create_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Path, Path]:
    monkeypatch.delenv("CHUNK_TUNER_API_TOKEN", raising=False)
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "a.md").write_text("# Hello\n\nThis is a test document." * 20)
    app = create_app()
    return TestClient(app), tmp_path, corpus


def test_health(client: tuple[TestClient, Path, Path]) -> None:
    c, *_ = client
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_strategies(client: tuple[TestClient, Path, Path]) -> None:
    c, *_ = client
    r = c.get("/list_strategies")
    assert r.status_code == 200
    names = {s["name"] for s in r.json()}
    assert "fixed_tokens" in names


def test_preview_chunks_valid(client: tuple[TestClient, Path, Path]) -> None:
    c, *_ = client
    r = c.post(
        "/preview_chunks",
        json={
            "text": "alpha beta " * 40,
            "strategy_name": "fixed_tokens",
            "config": {"max_tokens": 20},
        },
    )
    assert r.status_code == 200
    assert len(r.json()) > 0


def test_preview_chunks_invalid_strategy(client: tuple[TestClient, Path, Path]) -> None:
    c, *_ = client
    r = c.post(
        "/preview_chunks",
        json={"text": "x", "strategy_name": "nonexistent", "config": {}},
    )
    assert r.status_code == 400


def test_evaluate_chunking_dry_run(client: tuple[TestClient, Path, Path]) -> None:
    c, _, corpus = client
    r = c.post(
        "/evaluate_chunking",
        json={
            "path": str(corpus),
            "use_case": "rag_qa",
            "dry_run": True,
            "strategies": ["fixed_tokens"],
        },
    )
    assert r.status_code == 200
    assert "total_tokens" in r.json()


def test_evaluate_chunking_path_outside_base(client: tuple[TestClient, Path, Path]) -> None:
    c, *_ = client
    r = c.post("/evaluate_chunking", json={"path": "/etc/passwd", "use_case": "rag_qa"})
    assert r.status_code == 400


def test_recommend_config(client: tuple[TestClient, Path, Path]) -> None:
    c, _, corpus = client
    r = c.post(
        "/recommend_config",
        json={
            "path": str(corpus),
            "use_case": "rag_qa",
            "strategies": ["fixed_tokens"],
            "max_docs": 2,
        },
    )
    assert r.status_code == 200
    assert "best" in r.json()


def test_api_token_auth_blocks_without_bearer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNK_TUNER_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHUNK_TUNER_API_TOKEN", "secret-token")
    app = create_app()
    tc = TestClient(app)
    r = tc.get("/list_strategies")
    assert r.status_code == 401
    r_ok = tc.get("/list_strategies", headers={"Authorization": "Bearer secret-token"})
    assert r_ok.status_code == 200
    r_health = tc.get("/health")
    assert r_health.status_code == 200


def test_evaluate_chunking_dummy_reranker(client: tuple[TestClient, Path, Path]) -> None:
    c, _, corpus = client
    r = c.post(
        "/evaluate_chunking",
        json={"path": str(corpus), "strategies": ["fixed_tokens"], "reranker": "dummy"},
    )
    assert r.status_code == 200
    for res in r.json()["results"]:
        assert res["metrics"]["retrieval_mode"] == "dense"
        assert res["metrics"]["reranker"] == "dummy/rerank"


def test_evaluate_chunking_bm25_mode(client: tuple[TestClient, Path, Path]) -> None:
    from tests._extras import require_extra

    require_extra("bm25", "bm25s")
    c, _, corpus = client
    r = c.post(
        "/evaluate_chunking",
        json={"path": str(corpus), "strategies": ["fixed_tokens"], "retrieval_mode": "bm25"},
    )
    assert r.status_code == 200
    assert all(res["metrics"]["retrieval_mode"] == "bm25" for res in r.json()["results"])


def test_evaluate_chunking_invalid_retrieval_mode(client: tuple[TestClient, Path, Path]) -> None:
    c, _, corpus = client
    r = c.post("/evaluate_chunking", json={"path": str(corpus), "retrieval_mode": "sparse"})
    assert r.status_code == 422


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_invalid_reranker_spec(client: tuple[TestClient, Path, Path], route: str) -> None:
    c, _, corpus = client
    r = c.post(route, json={"path": str(corpus), "reranker": "local:"})
    assert r.status_code == 400
    assert "local:" in r.json()["detail"]


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_unknown_use_case_is_400(client: tuple[TestClient, Path, Path], route: str) -> None:
    c, _, corpus = client
    r = c.post(route, json={"path": str(corpus), "use_case": "bogus"})
    assert r.status_code == 400
    assert r.json()["detail"] == (
        "Unknown use_case 'bogus'. Valid choices: "
        "['rag_qa', 'search', 'summarization', 'code_assist']"
    )


def test_recommend_config_hybrid_dummy_reranker(client: tuple[TestClient, Path, Path]) -> None:
    from tests._extras import require_extra

    require_extra("bm25", "bm25s")
    c, _, corpus = client
    r = c.post(
        "/recommend_config",
        json={
            "path": str(corpus),
            "strategies": ["fixed_tokens"],
            "max_docs": 2,
            "retrieval_mode": "hybrid",
            "reranker": "dummy",
        },
    )
    assert r.status_code == 200
    best = r.json()["best"]["metrics"]
    assert best["retrieval_mode"] == "hybrid"
    assert best["reranker"] == "dummy/rerank"


def test_evaluate_chunking_contextualized(client: tuple[TestClient, Path, Path]) -> None:
    c, _, corpus = client
    r = c.post(
        "/evaluate_chunking",
        json={
            "path": str(corpus),
            "strategies": ["fixed_tokens"],
            "embedding_mode": "contextualized",
        },
    )
    assert r.status_code == 200
    assert all(res["metrics"]["embedding_mode"] == "contextualized" for res in r.json()["results"])


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_invalid_embedding_mode(client: tuple[TestClient, Path, Path], route: str) -> None:
    c, _, corpus = client
    r = c.post(route, json={"path": str(corpus), "embedding_mode": "late"})
    assert r.status_code == 422


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_contextualized_bm25_conflict(client: tuple[TestClient, Path, Path], route: str) -> None:
    c, _, corpus = client
    r = c.post(
        route,
        json={"path": str(corpus), "embedding_mode": "contextualized", "retrieval_mode": "bm25"},
    )
    assert r.status_code == 400
    assert "bm25" in r.json()["detail"]


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_generation_metrics_forwarded(
    client: tuple[TestClient, Path, Path], route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.api import routes

    c, _, corpus = client
    seen: dict = {}

    def fake_impl(path: str, use_case: str, **kwargs: object) -> dict:
        seen.update(kwargs)
        return {"ok": True}

    name = route.strip("/") + "_impl"
    monkeypatch.setattr(routes, name, fake_impl)
    assert c.post(route, json={"path": str(corpus)}).status_code == 200
    assert seen["generation_metrics"] is False
    r = c.post(route, json={"path": str(corpus), "generation_metrics": True})
    assert r.status_code == 200
    assert seen["generation_metrics"] is True


@pytest.mark.parametrize("route", ["/evaluate_chunking", "/recommend_config"])
def test_generation_metrics_without_ragas_is_400(
    client: tuple[TestClient, Path, Path], route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service

    c, _, corpus = client
    monkeypatch.setattr(service, "ragas_installed", lambda: False)
    r = c.post(route, json={"path": str(corpus), "generation_metrics": True})
    assert r.status_code == 400
    assert "chunktuner[ragas]" in r.json()["detail"]


def test_evaluate_chunking_dry_run_generation_cost(
    client: tuple[TestClient, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service

    c, _, corpus = client
    monkeypatch.setattr(service, "ragas_installed", lambda: True)
    r = c.post(
        "/evaluate_chunking",
        json={
            "path": str(corpus),
            "dry_run": True,
            "generate_dataset": True,
            "generation_metrics": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["generation_llm_calls"] > 0
    assert body["generation_model"]


def _no_fetch(self: object, url: str, *, timeout: float = 30.0) -> object:
    raise AssertionError("URLIngestor.ingest_url must not be called when URLs are disabled")


def test_url_inputs_400_when_gate_off(
    client: tuple[TestClient, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service

    c, *_ = client
    monkeypatch.delenv("CHUNK_TUNER_ALLOW_URLS", raising=False)
    monkeypatch.setattr(service.URLIngestor, "ingest_url", _no_fetch)
    url = "https://example.com/a.md"
    for route, body in (
        ("/evaluate_chunking", {"path": url, "dry_run": True}),
        ("/recommend_config", {"path": url, "strategies": ["fixed_tokens"]}),
        ("/preview_chunks", {"url": url, "strategy_name": "fixed_tokens"}),
    ):
        r = c.post(route, json=body)
        assert r.status_code == 400, route
        assert "CHUNK_TUNER_ALLOW_URLS=1" in r.json()["detail"]


def test_url_inputs_accepted_when_gate_on(
    client: tuple[TestClient, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunktuner.mcp import service
    from chunktuner.models import Document

    def fake(self: object, url: str, *, timeout: float = 30.0) -> Document:
        return Document(
            id="u", content="Remote text body. " * 40, content_type="text", source_url=url
        )

    c, *_ = client
    monkeypatch.setenv("CHUNK_TUNER_ALLOW_URLS", "1")
    monkeypatch.setattr(service.URLIngestor, "ingest_url", fake)
    url = "https://example.com/a.txt"
    r = c.post("/evaluate_chunking", json={"path": url, "dry_run": True})
    assert r.status_code == 200, r.text
    r = c.post("/preview_chunks", json={"url": url, "strategy_name": "fixed_tokens"})
    assert r.status_code == 200 and r.json()
    r = c.post("/preview_chunks", json={"strategy_name": "fixed_tokens"})
    assert r.status_code == 400


def test_repo_flag(client: tuple[TestClient, Path, Path], tmp_path: Path) -> None:
    c, base, corpus = client
    (corpus / "node_modules").mkdir()
    (corpus / "node_modules" / "v.js").write_text("function v() { return 1; }\n")
    (corpus / "m.py").write_text("def f():\n    return 1\n" * 10)
    r = c.post(
        "/evaluate_chunking",
        json={"path": str(corpus), "repo": True, "strategies": ["code_window"], "dry_run": True},
    )
    assert r.status_code == 200, r.text
    r = c.post("/evaluate_chunking", json={"path": str(corpus / "a.md"), "repo": True})
    assert r.status_code == 400
    assert "repo takes a local directory" in r.json()["detail"]
