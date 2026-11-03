"""Policy tests use fixed candidates, independent of model training."""
import math

import numpy as np
import pandas as pd
import pytest

from indielens.data import load_game_metadata
from indielens.evaluation import label_exposure_at_k, recall_at_k
from indielens.model import ImplicitALSRecommender, PopularityRecommender
from indielens.recommendation import Candidate, RecommendationService, rerank_indie


class FixedSource:
    """Stand-in for a future retriever; no ALS attributes are required."""

    def candidates(self, user_id):
        return [Candidate("played", 100), Candidate("AAA", -1),
                Candidate("missing", -1.1), Candidate("indie", -1.2)]


def test_service_boosts_full_pool_and_excludes_played_games():
    labels = {"played": "indie", "AAA": "AAA", "indie": "indie"}
    service = RecommendationService(FixedSource(), {"1": {"played"}}, labels, 0.3)
    assert service.recommend(1, 2) == ["indie", "AAA"]
    assert service.recommend_candidates("1", 1) == [Candidate("indie", -1.2)]
    # Unknown metadata remains eligible with its original score.
    assert service.recommend("1", 10) == ["indie", "AAA", "missing"]
    # Unknown users retain the source's baseline cold-start order.
    assert service.recommend("new", 2) == ["played", "AAA"]


def test_zero_boost_and_missing_metadata_preserve_source_order():
    seen = {"1": {"played"}}
    zero = RecommendationService(FixedSource(), seen, {"indie": "indie"}, 0)
    missing = RecommendationService(FixedSource(), seen, {}, 100)
    assert zero.recommend("1") == missing.recommend("1") == ["AAA", "missing", "indie"]
    candidates = [Candidate("z", 1), Candidate("a", 1)]
    assert rerank_indie(candidates, {}, 1) == candidates
    assert candidates == [Candidate("z", 1), Candidate("a", 1)]


@pytest.mark.parametrize("boost", [-1, float("nan"), float("inf")])
def test_invalid_boost_is_rejected(boost):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        RecommendationService(FixedSource(), {}, indie_boost=boost)
    with pytest.raises(ValueError):
        rerank_indie([], {}, boost)


def test_service_handles_no_eligible_games_and_invalid_k():
    service = RecommendationService(
        FixedSource(), {"1": {"played", "AAA", "missing", "indie"}}, indie_boost=100,
    )
    assert service.recommend("1") == []
    with pytest.raises(ValueError, match="k must be positive"):
        service.recommend("1", 0)


def test_metadata_keeps_unknown_separate_from_AAA(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("game,label\n indie ,indie\nAAA,AAA\nblank,\nexplicit,unknown\nNA,unknown\n")
    labels = load_game_metadata(path)
    assert labels == {"indie": "indie", "AAA": "AAA", "blank": "unknown",
                      "explicit": "unknown", "NA": "unknown"}
    assert labels.get("absent", "unknown") == "unknown"


@pytest.mark.parametrize("content,match", [
    ("game,status\na,indie\n", "game and label"),
    ("game,label\na,not_indie\n", "invalid metadata label"),
    ("game,label\na,indie\na,AAA\n", "conflicting metadata"),
    ("game,label\n ,AAA\n", "must not be blank"),
])
def test_metadata_rejects_invalid_records(tmp_path, content, match):
    path = tmp_path / "labels.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        load_game_metadata(path)


@pytest.mark.parametrize("kind", ["als", "popularity"])
def test_service_zero_boost_matches_existing_models(kind):
    interactions = pd.DataFrame({
        "user_id": ["1", "2", "2", "2"], "game": ["A", "B", "C", "D"],
    })
    if kind == "als":
        model = ImplicitALSRecommender(factors=2, iterations=2).fit(interactions)
        model.user_factors = np.array([[1., 0.], [0., 1.]])
        model.item_factors = np.array([[100., 0.], [-2., 0.], [-1., 0.], [-1., 0.]])
    else:
        model = PopularityRecommender().fit(interactions)
    service = RecommendationService(
        model, interactions.groupby("user_id")["game"].agg(set).to_dict(), {"B": "indie"},
    )
    for user in ["1", "2", "new"]:
        for k in [1, 2, 10]:
            assert service.recommend(user, k) == model.recommend(user, k)
    validation = pd.DataFrame({"user_id": ["1", "2"], "game": ["C", "A"]})
    assert recall_at_k(service, validation) == recall_at_k(model, validation)


def test_exposure_counts_unknown_slots_and_short_lists():
    service = RecommendationService(FixedSource(), {"1": {"played"}})
    validation = pd.DataFrame({"user_id": ["1", "1"], "game": ["AAA", "indie"]})
    shares = label_exposure_at_k(service, validation, {"AAA": "AAA", "indie": "indie"}, 10)
    assert shares == pytest.approx({"indie": 1/3, "AAA": 1/3, "unknown": 1/3})
    assert all(math.isnan(x) for x in label_exposure_at_k(service, validation.iloc[:0], {}).values())
    with pytest.raises(ValueError):
        label_exposure_at_k(service, validation, {}, 0)

"""
The arguments are tools pytest supplies automatically, called fixtures:
- monkeypatch: temporarily replaces variables or functions during the test. 
We’ll use it to control what the CLI loads and which split function it calls.
- capsys: captures printed output so we can check what the CLI displays.
"""
def test_cli_evaluates_only_existing_validation_split(monkeypatch, capsys):
    """The reserved partition permits counting, but no content access."""
    import sys
    from indielens import cli

    interactions = pd.DataFrame({"user_id": ["1", "2", "2"], "game": ["A", "B", "C"]})
    train_validation = interactions.copy()
    train = interactions.copy()
    validation = pd.DataFrame({"user_id": ["1"], "game": ["B"]})

    class ReservedPartition:
        # Defines what happens when Python calls len() on an instance:
        def __len__(self):
            return 1

        # Runs when code tries to access an attribute that the object does not have.
        def __getattr__(self, name):
            # Makes that access fail the test immediately, with the message:
            # This is a guard against unexpected use of the reserved partition, rather than a real test DataFrame.
            raise AssertionError("reserved test contents must not be accessed")

    split_seeds = []

    def split(frame, seed):
        split_seeds.append(seed)
        if seed == 42:
            assert frame is interactions
            return train_validation, ReservedPartition()
        assert seed == 43 and frame is train_validation
        return train, validation

    scored = []

    def recall(model, frame, k):
        assert frame is validation and k == 10
        scored.append(model)
        return recall_at_k(model, frame, k)

    def exposure(model, frame, labels, k):
        assert frame is validation and k == 10
        return label_exposure_at_k(model, frame, labels, k)

    monkeypatch.setattr(sys, "argv", ["indielens", "--data", __file__, "--indie-boost", "0.1"])
    monkeypatch.setattr(cli, "load_steam200k", lambda path: interactions)
    monkeypatch.setattr(cli, "split_leave_one_out", split)
    monkeypatch.setattr(cli, "recall_at_k", recall)
    monkeypatch.setattr(cli, "label_exposure_at_k", exposure)
    cli.main()
    assert split_seeds == [42, 43]
    assert len(scored) == 4
    assert "unknown=1.0000" in capsys.readouterr().out
