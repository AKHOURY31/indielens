"""Synthetic catalogs test matching without reading reserved interaction data."""
import json

import pandas as pd
import pytest

from indielens.match_metadata import (
    METADATA_FIELDS, load_store_metadata, match_catalog, normalize_title, run_matching,
)


def store_frame(names):
    return pd.DataFrame([
        {"appid": str(index + 1), "name": name, "developer": "Studio",
         "publisher": "Publisher", "genres": "Indie", "steamspy_tags": "Action;Indie"}
        for index, name in enumerate(names)
    ], columns=METADATA_FIELDS)


def test_title_normalization_handles_unicode_case_and_whitespace():
    assert normalize_title("  CAFE\u0301\tGame\n") == normalize_title("Café Game")
    assert normalize_title("Game\u00a0 Name") == "game name"
    assert normalize_title(normalize_title("CAFÉ")) == normalize_title("CAFÉ")


@pytest.mark.parametrize("left,right", [
    ("Game: Two", "Game Two"), ("Game™", "Game"),
    ("Game Deluxe", "Game"), ("Café", "Cafe"), ("Game²", "Game2"),
])
def test_normalization_preserves_distinguishing_characters(left, right):
    assert normalize_title(left) != normalize_title(right)


def test_unique_match_keeps_original_game_key_and_supporting_evidence():
    result = match_catalog(["GAME A"], store_frame(["Game A"]))
    row = result.iloc[0]
    assert row["game"] == "GAME A"
    assert row["match_status"] == "matched"
    assert row["appid"] == "1" and row["developer"] == "Studio"
    assert row["genres"] == "Indie" and row["steamspy_tags"] == "Action;Indie"
    assert "label" not in result.columns  # Matching must not verify classifications.


def test_duplicate_normalized_metadata_names_are_ambiguous():
    result = match_catalog(["Game"], store_frame(["Game", " GAME "]))
    row = result.iloc[0]
    assert row["match_status"] == "ambiguous"
    assert row["review_reason"] == "duplicate_metadata_name"
    assert row["appid"] == "" and row["metadata_match_count"] == 2
    assert len(json.loads(row["candidate_metadata"])) == 2


def test_even_identical_duplicate_metadata_rows_require_review():
    frame = store_frame(["Game"])
    result = match_catalog(["Game"], pd.concat([frame, frame]))
    assert result.iloc[0]["match_status"] == "ambiguous"


def test_catalog_normalization_collisions_are_not_automatically_merged():
    result = match_catalog(["Game", "GAME", "Game"], store_frame(["game"]))
    assert len(result) == 2
    assert result["match_status"].tolist() == ["ambiguous", "ambiguous"]
    assert result["catalog_title_count"].tolist() == [2, 2]


def test_unmatched_title_remains_unmatched_and_has_no_AAA_label():
    result = match_catalog(["Missing", "Game Demo"], store_frame(["Game"]))
    assert result["match_status"].tolist() == ["unmatched", "unmatched"]
    assert (result["appid"] == "").all()
    assert (result["candidate_metadata"] == "[]").all()


def test_missing_appid_requires_review():
    metadata = store_frame(["Game"])
    metadata.loc[0, "appid"] = ""
    row = match_catalog(["Game"], metadata).iloc[0]
    assert row["match_status"] == "ambiguous"
    assert row["review_reason"] == "missing_appid"


def test_store_loader_validates_fields_and_preserves_literal_NA(tmp_path):
    path = tmp_path / "steam.csv"
    metadata = store_frame(["NA"])
    metadata.to_csv(path, index=False)
    assert load_store_metadata(path).iloc[0]["name"] == "NA"
    metadata.drop(columns="genres").to_csv(path, index=False)
    with pytest.raises(ValueError, match="genres"):
        load_store_metadata(path)


def test_matching_is_independent_of_input_order():
    metadata = store_frame(["Game", " GAME ", "Other"])
    pd.testing.assert_frame_equal(
        match_catalog(["Other", "Game", "Missing"], metadata),
        match_catalog(["Missing", "Game", "Other"], metadata.iloc[::-1]),
    )


def test_command_outputs_are_reproducible_and_do_not_overwrite_reviews(tmp_path):
    interactions = tmp_path / "steam-200k.csv"
    interactions.write_text("1,Game,purchase,1,0\n2,Missing,purchase,1,0\n", encoding="utf-8")
    metadata = tmp_path / "steam.csv"
    store_frame(["Game", "Other", " OTHER "]).to_csv(metadata, index=False)
    first = tmp_path / "first"
    second = tmp_path / "second"
    summary = run_matching(interactions, metadata, first)
    run_matching(interactions, metadata, second)
    assert summary["catalog_titles"] == 2 and summary["matching_coverage"] == 0.5
    assert summary["metadata_duplicate_name_groups"] == 1
    assert len(pd.read_csv(first / "metadata-duplicate-names.csv")) == 2
    for filename in ["catalog-matches.csv", "matching-review.csv", "matching-summary.json",
                     "metadata-duplicate-names.csv"]:
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    with pytest.raises(FileExistsError, match="choose a new directory"):
        run_matching(interactions, metadata, first)
