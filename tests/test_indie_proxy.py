"""Steam-tag proxies remain separate from reviewed indie/AAA labels."""
import pandas as pd
import pytest

from indielens.indie_proxy import has_indie_token, load_proxy_states, proxy_from_matches
from indielens.evaluate_indie_proxy import evaluate_proxy, run_experiment
from indielens.recommendation import Candidate, RecommendationService


@pytest.mark.parametrize("value,expected", [
    ("Indie", True), ("Action;INDIE;Puzzle", True), (" action ; indie ; ", True),
    ("Indie-like", False), ("NotIndie;Action", False), ("Indie Games", False),
    ("Action,Indie", False), ("", False), ("; ;", False),
])
def test_exact_semicolon_token(value, expected):
    assert has_indie_token(value) is expected


def example_matches():
    return pd.DataFrame([
        {"game": "Tagged Genre", "match_status": "matched", "genres": "Indie;Action", "steamspy_tags": ""},
        {"game": "Tagged Tags", "match_status": "matched", "genres": "Action", "steamspy_tags": "indie"},
        {"game": "Plain", "match_status": "matched", "genres": "Action", "steamspy_tags": "NotIndie"},
        {"game": "Ambiguous", "match_status": "ambiguous", "genres": "Indie", "steamspy_tags": "Indie"},
        {"game": "Missing", "match_status": "unmatched", "genres": "", "steamspy_tags": ""},
        {"game": "Empty Evidence", "match_status": "matched", "genres": "", "steamspy_tags": " "},
    ])


def test_proxy_states_keep_missing_and_ambiguous_separate_from_untagged():
    original = example_matches()
    before = original.copy(deep=True)
    result = proxy_from_matches(original).set_index("game")
    assert result.loc["Tagged Genre", "state"] == "indie_tagged"
    assert result.loc["Tagged Tags", "indie_tagged"] == "true"
    assert result.loc["Plain", "state"] == "not_indie_tagged"
    assert result.loc["Plain", "indie_tagged"] == "false"
    for game in ["Missing", "Ambiguous", "Empty Evidence"]:
        assert result.loc[game, "state"] == "unknown_metadata"
        assert result.loc[game, "indie_tagged"] == ""
    pd.testing.assert_frame_equal(original, before)
    assert "label" not in result.columns


def test_proxy_artifact_preserves_original_identifiers_and_validates_states(tmp_path):
    path = tmp_path / "proxy.csv"
    matches = example_matches()
    matches.loc[0, "game"] = "  Original GAME: Title  "
    proxy_from_matches(matches).to_csv(path, index=False)
    states = load_proxy_states(path)
    assert states["  Original GAME: Title  "] == "indie_tagged"
    path.write_text("game,state\nGame,AAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid proxy state"):
        load_proxy_states(path)


def test_duplicate_artifact_identifiers_are_rejected():
    matches = example_matches()
    with pytest.raises(ValueError, match="unique"):
        proxy_from_matches(pd.concat([matches, matches]))


class FixedSource:
    def candidates(self, user_id):
        return [Candidate("played", 100), Candidate("plain", .9),
                Candidate("unknown", .85), Candidate("tagged", .8)]


def test_proxy_service_preserves_zero_boost_seen_exclusion_and_original_scores():
    seen = {"1": {"played"}}
    baseline = RecommendationService(FixedSource(), seen)
    zero = RecommendationService(FixedSource(), seen, boosted_games={"played", "tagged"})
    boosted = RecommendationService(
        FixedSource(), seen, indie_boost=.2, boosted_games={"played", "tagged"},
    )
    assert zero.recommend("1") == baseline.recommend("1") == ["plain", "unknown", "tagged"]
    assert boosted.recommend("1") == ["tagged", "plain", "unknown"]
    assert boosted.recommend_candidates("1", 1) == [Candidate("tagged", .8)]
    assert boosted.labels == {}  # No proxy is silently turned into a verified label.


def test_verified_labels_remain_available_and_explicit_proxy_set_takes_precedence():
    seen = {"1": {"played"}}
    reviewed = RecommendationService(FixedSource(), seen, {"tagged": "indie"}, .2)
    explicit_empty_proxy = RecommendationService(
        FixedSource(), seen, {"tagged": "indie"}, .2, boosted_games=set(),
    )
    assert reviewed.recommend("1", 1) == ["tagged"]
    assert explicit_empty_proxy.recommend("1", 1) == ["plain"]


def test_proxy_metrics_and_candidate_reuse():
    class Source:
        calls = 0

        def candidates(self, user_id):
            self.calls += 1
            return [Candidate("played", 100)] + [
                Candidate(f"plain{i}", .9 - i / 100) for i in range(9)
            ] + [Candidate("unknown", .81), Candidate("tagged", .8)]

    source = Source()
    validation = pd.DataFrame({"user_id": ["1"], "game": ["tagged"]})
    states = {f"plain{i}": "not_indie_tagged" for i in range(9)}
    states["tagged"] = "indie_tagged"
    result = evaluate_proxy(source, {"1": {"played"}}, validation, states, (0., .2))
    assert source.calls == 1
    assert result["recall_at_10"].tolist() == [0., 1.]
    assert result["indie_tagged_exposure_at_10"].tolist() == [0., .1]
    assert result["unknown_metadata_exposure_at_10"].tolist() == [.1, 0.]


def test_experiment_fits_once_and_never_inspects_reserved_partition(tmp_path, monkeypatch):
    from indielens import evaluate_indie_proxy as experiment

    matches_path = tmp_path / "matches.csv"
    example_matches().to_csv(matches_path, index=False)
    matches_before = matches_path.read_bytes()
    data_path = tmp_path / "interactions.csv"
    data_path.write_text("synthetic input", encoding="utf-8")
    interactions = pd.DataFrame({"user_id": ["1"] * 6, "game": example_matches()["game"]})
    train_validation = interactions.copy()
    train = interactions.copy()
    validation = pd.DataFrame({"user_id": ["1"], "game": ["tagged"]})
    seeds = []
    fits = []

    class Reserved:
        def __getattr__(self, name):
            raise AssertionError("reserved partition must not be inspected")

    def split(frame, seed):
        seeds.append(seed)
        if seed == 42:
            assert frame is interactions
            return train_validation, Reserved()
        assert seed == 43 and frame is train_validation
        return train, validation

    class Model(FixedSource):
        games = ["plain", "unknown", "tagged"]

        def __init__(self, **kwargs):
            assert kwargs == dict(factors=64, alpha=10., regularization=.1, iterations=20, random_state=42)

        def fit(self, frame):
            assert frame is train
            fits.append(frame)
            return self

    monkeypatch.setattr(experiment, "load_steam200k", lambda path: interactions)
    monkeypatch.setattr(experiment, "split_leave_one_out", split)
    monkeypatch.setattr(experiment, "ImplicitALSRecommender", Model)
    summary = run_experiment(data_path, matches_path, tmp_path / "output", (0., .1))
    assert len(fits) == 1 and seeds == [42, 43]
    assert summary["zero_boost_rankings_preserved"] is True
    assert matches_path.read_bytes() == matches_before
    with pytest.raises(FileExistsError):
        run_experiment(data_path, matches_path, tmp_path / "output", (0., .1))
