"""HTTP behavior is tested with a fake source, without fitting ALS."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from indielens.api import create_app
from indielens.inference import InferenceBackend
from indielens.recommendation import Candidate


class FakeSource:
    def candidates(self, user_id):
        if user_id == "known":
            return [Candidate("played", 99), Candidate("plain", .8),
                    Candidate("tagged", .79), Candidate("missing", -.2)]
        return [Candidate("plain", 5), Candidate("tagged", 4), Candidate("missing", 1)]


def fake_backend():
    return InferenceBackend(
        FakeSource(), {"known": {"played"}},
        {"played": "indie_tagged", "plain": "not_indie_tagged", "tagged": "indie_tagged"},
        model_id="fake-model",
    )


@pytest.fixture
def client():
    with TestClient(create_app(loader=lambda path: fake_backend())) as test_client:
        yield test_client


def test_health_and_response_structure(client):
    assert client.get("/health").json() == {
        "status": "ok", "artifacts_loaded": True, "model_id": "fake-model",
    }
    response = client.get("/recommendations/known?top_k=3")
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "fake-model" and body["score_type"] == "als_dot_product"
    assert body["indie_boost"] == body["applied_indie_boost"] == .025
    assert body["fallback_used"] is False
    assert [item["game_id"] for item in body["recommendations"]] == ["tagged", "plain", "missing"]
    assert [item["rank"] for item in body["recommendations"]] == [1, 2, 3]
    tagged = body["recommendations"][0]
    assert tagged["relevance_score"] == .79
    assert tagged["adjusted_ranking_score"] == pytest.approx(.815)
    assert tagged["proxy_state"] == "indie_tagged"
    missing = body["recommendations"][2]
    assert missing["relevance_score"] == -.2  # Scores are not probabilities.
    assert missing["proxy_state"] == "unknown_metadata"
    assert missing["adjusted_ranking_score"] == -.2


def test_zero_boost_and_request_settings_do_not_leak(client):
    baseline = client.get("/recommendations/known?top_k=2&indie_boost=0").json()
    assert [item["game_id"] for item in baseline["recommendations"]] == ["plain", "tagged"]
    assert all(item["relevance_score"] == item["adjusted_ranking_score"] for item in baseline["recommendations"])
    boosted = client.get("/recommendations/known?top_k=1&indie_boost=1").json()
    assert boosted["recommendations"][0]["game_id"] == "tagged"  # Played game stays excluded.
    again = client.get("/recommendations/known?top_k=2&indie_boost=0").json()
    assert again == baseline


def test_unknown_user_receives_unboosted_popularity_fallback(client):
    response = client.get("/recommendations/new-user?top_k=2&indie_boost=1")
    assert response.status_code == 200
    body = response.json()
    assert body["fallback_used"] is True
    assert body["score_type"] == "popularity_unique_user_count"
    assert body["applied_indie_boost"] == 0
    assert [item["game_id"] for item in body["recommendations"]] == ["plain", "tagged"]
    assert body["recommendations"][1]["adjusted_ranking_score"] == 4


@pytest.mark.parametrize("query", [
    "top_k=0", "top_k=-1", "top_k=101", "top_k=1.5", "top_k=abc",
    "indie_boost=-0.1", "indie_boost=nan", "indie_boost=inf", "indie_boost=-inf",
    "indie_boost=abc",
])
def test_invalid_parameters_return_422(client, query):
    assert client.get(f"/recommendations/known?{query}").status_code == 422


def test_invalid_user_id_is_rejected(client):
    assert client.get("/recommendations/%20").status_code == 422


def test_loader_runs_once_per_startup_not_per_request(tmp_path):
    calls = []

    def loader(path):
        calls.append(path)
        return fake_backend()

    app = create_app(tmp_path, loader=loader)
    assert calls == []
    with TestClient(app) as client:
        client.get("/health")
        client.get("/recommendations/known")
        client.get("/recommendations/known?indie_boost=0")
        assert calls == [tmp_path]
    assert app.state.backend is None


@pytest.mark.parametrize("error", [FileNotFoundError("missing bundle"), ValueError("corrupt bundle")])
def test_missing_or_invalid_artifacts_are_unavailable(error):
    def loader(path):
        raise error

    with TestClient(create_app(Path("missing"), loader=loader)) as client:
        assert client.get("/health").status_code == 503
        response = client.get("/recommendations/known")
        assert response.status_code == 503
        assert "offline export" in response.json()["detail"]


def test_environment_artifact_directory_is_used(tmp_path, monkeypatch):
    monkeypatch.setenv("INDIELENS_ARTIFACT_DIR", str(tmp_path))
    calls = []

    def loader(path):
        calls.append(path)
        return fake_backend()

    with TestClient(create_app(loader=loader)) as client:
        assert client.get("/health").status_code == 200
    assert calls == [tmp_path]
