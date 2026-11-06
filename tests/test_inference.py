"""Inference exports preserve model behavior and never require pickle loading."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from indielens.inference import fingerprint, load_inference, save_inference
from indielens.model import ImplicitALSRecommender, PopularityRecommender
from indielens.recommendation import RecommendationService


def fixed_model():
    """Hand-set factors isolate serialization from ALS optimization."""
    interactions = pd.DataFrame({"user_id": ["1", "2", "2", "2"], "game": ["A", "B", "C", "D"]})
    model = ImplicitALSRecommender(factors=2, iterations=2)
    model.users, model.games = np.array(["1", "2"]), np.array(["A", "B", "C", "D"])
    model.user_to_index = {"1": 0, "2": 1}
    model.game_to_index = {game: i for i, game in enumerate(model.games)}
    model.interaction_matrix = csr_matrix(np.array([[1, 0, 0, 0], [0, 1, 1, 1]], dtype=np.float32))
    model.user_factors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    model.item_factors = np.array([[100., 0.], [-2., 0.], [-1., 0.], [-1., 0.]], dtype=np.float32)
    model.popularity_fallback = PopularityRecommender().fit(interactions)
    return model


def make_bundle(path):
    model = fixed_model()
    save_inference(model, {"B": "indie_tagged", "C": "not_indie_tagged"}, path, {"test_fixture": True})
    return model


def refresh_checksum(path, filename):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][filename] = fingerprint(path / filename)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_roundtrip_preserves_scores_rankings_seen_history_and_fallback(tmp_path, monkeypatch):
    path = tmp_path / "bundle"
    model = make_bundle(path)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Inference must never fit a model")

    monkeypatch.setattr(ImplicitALSRecommender, "fit", forbidden_fit)
    restored = load_inference(path)
    for user in ["1", "2", "new"]:
        for k in [1, 10]:
            actual = restored.recommend(user, k, 0)["recommendations"]
            expected = model.candidates(user)[:k]
            assert [item["game_id"] for item in actual] == [item.game_id for item in expected]
            assert [item["relevance_score"] for item in actual] == [item.relevance_score for item in expected]
    assert restored.service.seen == {"1": {"A"}, "2": {"B", "C", "D"}}
    expected_service = RecommendationService(
        model, restored.service.seen, indie_boost=2, boosted_games={"B"},
    )
    actual = restored.recommend("1", 10, 2)["recommendations"]
    assert [item["game_id"] for item in actual] == expected_service.recommend("1", 10)
    assert actual[0]["game_id"] == "B"
    assert actual[0]["relevance_score"] == -2
    assert actual[0]["adjusted_ranking_score"] == 0
    assert restored.recommend("new", 10, 2)["applied_indie_boost"] == 0
    assert not list(path.glob("*.pkl"))


def test_bundle_refuses_overwrite_and_detects_missing_or_changed_files(tmp_path):
    path = tmp_path / "bundle"
    model = make_bundle(path)
    with pytest.raises(FileExistsError):
        save_inference(model, {}, path, {})
    with pytest.raises(FileNotFoundError):
        load_inference(tmp_path / "missing")
    with (path / "catalog.json").open("a", encoding="utf-8") as target:
        target.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        load_inference(path)


@pytest.mark.parametrize("kind", ["object", "shape", "nan"])
def test_invalid_factor_arrays_are_rejected_without_pickle(tmp_path, kind):
    path = tmp_path / "bundle"
    make_bundle(path)
    factors = np.ones((2, 2), dtype=np.float32)
    if kind == "object":
        factors = np.array([["not", "numeric"], ["no", "pickle"]], dtype=object)
    elif kind == "shape":
        factors = np.ones((1, 2), dtype=np.float32)
    else:
        factors[0, 0] = np.nan
    np.savez_compressed(path / "factors.npz", user_factors=factors, item_factors=np.ones((4, 2), dtype=np.float32))
    refresh_checksum(path, "factors.npz")
    with pytest.raises(ValueError):
        load_inference(path)


@pytest.mark.parametrize("field,value", [
    ("users", ["1", "1"]), ("seen_game_indices", [[99], [1, 2, 3]]),
    ("popularity", [[]]), ("proxy_states", {"A": "AAA"}),
])
def test_invalid_catalog_data_is_rejected(tmp_path, field, value):
    path = tmp_path / "bundle"
    make_bundle(path)
    catalog_path = path / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog[field] = value
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    refresh_checksum(path, "catalog.json")
    with pytest.raises(ValueError):
        load_inference(path)


def test_api_startup_loads_actual_bundle_without_training(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from indielens.api import create_app

    path = tmp_path / "bundle"
    make_bundle(path)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Startup and requests must never train")

    monkeypatch.setattr(ImplicitALSRecommender, "fit", forbidden_fit)
    with TestClient(create_app(path)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/recommendations/1?indie_boost=0").json()["recommendations"][0]["game_id"] == "C"
        assert client.get("/recommendations/new").json()["fallback_used"] is True


def test_offline_export_fits_only_training_partition_once(tmp_path, monkeypatch):
    from indielens import export_model as command

    data_path, proxy_path = tmp_path / "steam.csv", tmp_path / "proxy.csv"
    data_path.write_text("fixture input", encoding="utf-8")
    proxy_path.write_text("game,state\nA,unknown_metadata\nB,indie_tagged\nC,not_indie_tagged\nD,unknown_metadata\n")
    interactions = pd.DataFrame({"user_id": ["1", "2", "2", "2"], "game": ["A", "B", "C", "D"]})
    train_validation, train = interactions.copy(), interactions.copy()
    seeds, fits = [], []

    class Reserved:
        def __getattr__(self, name):
            raise AssertionError("Reserved test must not be inspected")

    def split(frame, seed):
        seeds.append(seed)
        if seed == 42:
            assert frame is interactions
            return train_validation, Reserved()
        assert seed == 43 and frame is train_validation
        return train, pd.DataFrame()

    def fit(self, frame):
        assert frame is train
        assert (self.factors, self.alpha, self.regularization, self.iterations, self.random_state) == (64, 10., .1, 20, 42)
        fits.append(frame)
        self.__dict__.update(fixed_model().__dict__)
        return self

    monkeypatch.setattr(command, "load_steam200k", lambda path: interactions)
    monkeypatch.setattr(command, "split_leave_one_out", split)
    monkeypatch.setattr(ImplicitALSRecommender, "fit", fit)
    manifest = command.export_model(data_path, proxy_path, tmp_path / "bundle")
    assert seeds == [42, 43] and len(fits) == 1
    assert manifest["source_provenance"]["interactions"]["sha256"] == fingerprint(data_path)
    assert manifest["training_partition"] == "train_only"
