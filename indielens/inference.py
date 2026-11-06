"""Inference artifact IO and a model-independent wrapper around the service.

The bundle uses JSON and numeric NPZ arrays, with pickle loading disabled.
Restoration attaches saved state to the existing model; it never calls fit().
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .indie_proxy import PROXY_STATES
from .model import ImplicitALSRecommender, PopularityRecommender
from .recommendation import RecommendationService


DEFAULT_ARTIFACT_DIR = Path("data/processed/experiment-006")
DEFAULT_INDIE_BOOST = 0.025
ARTIFACT_VERSION = 1


def fingerprint(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


class InferenceBackend:
    """Format service results without accessing any model's internal factors."""

    def __init__(self, source, seen, states, model_id="development-als"):
        self.states = dict(states)
        self.model_id = model_id
        promoted = {game for game, state in states.items() if state == "indie_tagged"}
        self.service = RecommendationService(
            source, seen, indie_boost=DEFAULT_INDIE_BOOST, boosted_games=promoted,
        )

    def recommend(self, user_id: str, top_k: int, indie_boost: float) -> dict:
        user_id = str(user_id)
        known = user_id in self.service.seen
        effective_boost = indie_boost if known else 0.0
        candidates = self.service.recommend_candidates(user_id, top_k, indie_boost=indie_boost)
        return {
            "user_id": user_id, "model_id": self.model_id, "top_k": top_k,
            "indie_boost": indie_boost, "applied_indie_boost": effective_boost,
            "fallback_used": not known,
            "score_type": "als_dot_product" if known else "popularity_unique_user_count",
            "recommendations": [
                {
                    "game_id": candidate.game_id, "rank": rank,
                    "relevance_score": candidate.relevance_score,
                    "proxy_state": self.states.get(candidate.game_id, "unknown_metadata"),
                    "adjusted_ranking_score": candidate.relevance_score + (
                        effective_boost if candidate.game_id in self.service.boosted_games else 0.0
                    ),
                }
                for rank, candidate in enumerate(candidates, start=1)
            ],
        }


def save_inference(model, states, output_dir: Path, provenance: dict) -> dict:
    """Save a fitted ALS instance to a fresh directory without pickling it."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    arrays_path = output_dir / "factors.npz"
    catalog_path = output_dir / "catalog.json"
    np.savez_compressed(arrays_path, user_factors=model.user_factors, item_factors=model.item_factors)
    catalog = {
        "users": list(model.users), "games": list(model.games),
        "seen_game_indices": [model.interaction_matrix.getrow(i).indices.tolist() for i in range(len(model.users))],
        "popularity": [
            [model.game_to_index[game], int(score)]
            for game, score in model.popularity_fallback.popularity.items()
        ],
        "proxy_states": {game: states.get(game, "unknown_metadata") for game in model.games},
    }
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "artifact_version": ARTIFACT_VERSION, "model_type": "implicit_als",
        "training_partition": "train_only", "test_split_seed": 42, "validation_split_seed": 43,
        "model_settings": {
            "factors": model.factors, "alpha": model.alpha, "regularization": model.regularization,
            "iterations": model.iterations, "random_state": model.random_state,
        },
        "dimensions": {"users": len(model.users), "games": len(model.games)},
        "provisional_api_indie_boost": DEFAULT_INDIE_BOOST,
        "proxy_policy": "Steam Indie-tag discovery proxy; no studio verification",
        "source_provenance": provenance,
        "files": {"factors.npz": fingerprint(arrays_path), "catalog.json": fingerprint(catalog_path)},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_inference(artifact_dir: Path) -> InferenceBackend:
    """Validate and restore saved inference state; never load pickle or retrain.

    Checksums detect damaged or accidentally mixed files. They do not authenticate
    a bundle's publisher: use bundles exported by this project in a trusted location.
    """
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Inference manifest must be a JSON object")
    if manifest.get("artifact_version") != ARTIFACT_VERSION or manifest.get("model_type") != "implicit_als":
        raise ValueError("Unsupported inference artifact version or model type")
    if (manifest.get("training_partition"), manifest.get("test_split_seed"), manifest.get("validation_split_seed")) != ("train_only", 42, 43):
        raise ValueError("Expected training-only artifacts with split seeds 42/43")
    for filename in ("factors.npz", "catalog.json"):
        if fingerprint(artifact_dir / filename) != manifest["files"].get(filename):
            raise ValueError(f"Inference artifact checksum mismatch: {filename}")
    catalog = json.loads((artifact_dir / "catalog.json").read_text(encoding="utf-8"))
    if not isinstance(catalog, dict):
        raise ValueError("Inference catalog must be a JSON object")
    users, games = catalog["users"], catalog["games"]
    for values in (users, games):
        if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Catalog identifiers must be nonempty strings")
        if len(values) != len(set(values)) or values != sorted(values):
            raise ValueError("Catalog identifiers must be unique and in training order")
    if manifest["dimensions"] != {"users": len(users), "games": len(games)}:
        raise ValueError("Catalog dimensions do not match manifest")
    settings = manifest["model_settings"]
    with np.load(artifact_dir / "factors.npz", allow_pickle=False) as arrays:
        user_factors = arrays["user_factors"]
        item_factors = arrays["item_factors"]
    for factors, rows in ((user_factors, len(users)), (item_factors, len(games))):
        if factors.shape != (rows, settings["factors"]) or factors.dtype.kind != "f" or not np.isfinite(factors).all():
            raise ValueError("Invalid inference factor shape, dtype, or values")
    histories = catalog["seen_game_indices"]
    if not isinstance(histories, list) or len(histories) != len(users):
        raise ValueError("Seen history does not match user mapping")
    user_rows, game_columns = [], []
    seen = {}
    for i, indices in enumerate(histories):
        if not isinstance(indices, list) or not indices or any(type(index) is not int or not 0 <= index < len(games) for index in indices):
            raise ValueError("Invalid seen-game index")
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate seen-game indices")
        user_rows.extend([i] * len(indices))
        game_columns.extend(indices)
        seen[users[i]] = {games[index] for index in indices}
    popularity = catalog["popularity"]
    if not isinstance(popularity, list) or any(not isinstance(entry, list) or len(entry) != 2 for entry in popularity):
        raise ValueError("Invalid popularity fallback records")
    if len(popularity) != len(games) or {entry[0] for entry in popularity} != set(range(len(games))):
        raise ValueError("Popularity fallback must cover the training catalog exactly once")
    if any(type(index) is not int or type(count) is not int or count < 1 for index, count in popularity):
        raise ValueError("Invalid popularity fallback counts")
    states = catalog["proxy_states"]
    if not isinstance(states, dict) or set(states) != set(games) or not set(states.values()).issubset(PROXY_STATES):
        raise ValueError("Invalid inference proxy states")
    model = ImplicitALSRecommender(**settings)
    model.users, model.games = np.array(users), np.array(games)
    model.user_to_index = {user: i for i, user in enumerate(users)}
    model.game_to_index = {game: i for i, game in enumerate(games)}
    model.user_factors, model.item_factors = user_factors, item_factors
    model.interaction_matrix = csr_matrix(
        (np.ones(len(user_rows), dtype=np.float32), (user_rows, game_columns)),
        shape=(len(users), len(games)),
    )
    fallback = PopularityRecommender()
    fallback.seen = seen
    fallback.popularity = pd.Series(
        [count for _, count in popularity], index=[games[index] for index, _ in popularity],
    )
    model.popularity_fallback = fallback
    return InferenceBackend(model, seen, states, model_id=fingerprint(manifest_path)[:12])
