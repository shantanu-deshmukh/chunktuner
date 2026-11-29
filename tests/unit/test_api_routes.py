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
