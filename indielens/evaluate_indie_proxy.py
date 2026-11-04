"""Evaluate a Steam Indie-tag proxy on validation, reusing saved title matches."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .data import load_steam200k
from .evaluation import split_leave_one_out
from .indie_proxy import PROXY_STATES, load_proxy_states, proxy_from_matches
from .model import ImplicitALSRecommender
from .recommendation import RecommendationService, validate_indie_boost


DEFAULT_BOOSTS = (0.0, 0.025, 0.05, 0.1, 0.2)


class _OneUserCache:
    """Reuse one user's full candidate list across boosts, with bounded memory."""

    def __init__(self, source):
        self.source = source
        self.user_id = None
        self.current = []

    def candidates(self, user_id):
        if user_id != self.user_id:
            self.current = self.source.candidates(user_id)
            self.user_id = user_id
        return self.current


def evaluate_proxy(source, seen, validation, states, boosts=DEFAULT_BOOSTS):
    """Compute leave-one-out Recall@10 and slot exposure on identical rankings.

    The source is already fitted. No fitting or split access occurs here. Only
    the current user's candidates are cached; policy still runs in the service.
    """
    if validation.empty or validation["user_id"].duplicated().any():
        raise ValueError("expected nonempty leave-one-out validation with one row per user")
    if 0.0 not in boosts or len(set(boosts)) != len(boosts):
        raise ValueError("boosts must be unique and include zero")
    for boost in boosts:
        validate_indie_boost(boost)
    if not set(states.values()).issubset(PROXY_STATES):
        raise ValueError("invalid proxy state")
    source_cache = _OneUserCache(source)
    promoted = {game for game, state in states.items() if state == "indie_tagged"}
    
    services = {
        boost: RecommendationService(source_cache, seen, indie_boost=boost, boosted_games=promoted)
        for boost in boosts
    } # This is dictionnary comprehension
    
    counts = {boost: Counter() for boost in boosts}
    hits = Counter()
    for row in validation.itertuples(index=False):
        user_id = str(row.user_id)
        baseline = [
            candidate.game_id for candidate in source_cache.candidates(user_id)
            if candidate.game_id not in seen.get(user_id, set()) and isfinite(candidate.relevance_score)
        ][:10]
        for boost, service in services.items():
            recommendations = service.recommend(user_id, 10)
            if boost == 0 and recommendations != baseline:
                raise AssertionError("zero boost changed the source ranking")
            hits[boost] += row.game in recommendations
            counts[boost].update(states.get(game, "unknown_metadata") for game in recommendations)
    results = []
    for boost in boosts:
        slots = sum(counts[boost].values())
        results.append({
            "boost": boost, "validation_users": len(validation), "validation_hits": hits[boost],
            "recall_at_10": hits[boost] / len(validation), "recommendation_slots": slots,
            **{
                f"{state}_exposure_at_10": counts[boost][state] / slots if slots else float("nan")
                for state in PROXY_STATES
            },
        })
    return pd.DataFrame(results)


def run_experiment(data_path: Path, matches_path: Path, output_dir: Path, boosts=DEFAULT_BOOSTS):
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {output_dir}")
    matches = pd.read_csv(matches_path, dtype=str, keep_default_na=False)
    proxy = proxy_from_matches(matches)
    interactions = load_steam200k(data_path)
    if set(proxy["game"]) != set(interactions["game"]):
        raise ValueError("Step 1 artifact does not cover exactly the interaction catalog")
    train_validation, reserved_test = split_leave_one_out(interactions, seed=42)
    del reserved_test
    train, validation = split_leave_one_out(train_validation, seed=43)
    output_dir.mkdir(parents=True, exist_ok=False)
    proxy_path = output_dir / "steam-indie-proxy.csv"
    proxy.to_csv(proxy_path, index=False, encoding="utf-8")
    states = load_proxy_states(proxy_path)
    print("Fitting the unchanged ALS baseline once on Steam 200K training interactions...", flush=True)
    model = ImplicitALSRecommender(
        factors=64, alpha=10.0, regularization=0.1, iterations=20, random_state=42,
    ).fit(train)
    seen = train.groupby("user_id")["game"].agg(set).to_dict()
    with threadpool_limits(limits=1, user_api="blas"):
        results = evaluate_proxy(model, seen, validation, states, boosts)
    results.to_csv(output_dir / "validation-results.csv", index=False)
    summary = {
        "policy": "Steam Indie-token discovery proxy; no studio verification or AAA classification",
        "matches_sha256": sha256(matches_path.read_bytes()).hexdigest(),
        "interactions_sha256": sha256(data_path.read_bytes()).hexdigest(),
        "proxy_sha256": sha256(proxy_path.read_bytes()).hexdigest(),
        "catalog_titles": len(proxy),
        "matched_titles": int(matches["match_status"].eq("matched").sum()),
        "title_matching_coverage": float(matches["match_status"].eq("matched").mean()),
        "catalog_proxy_counts": {state: int(proxy["state"].eq(state).sum()) for state in PROXY_STATES},
        "training_catalog_titles": len(model.games),
        "training_catalog_proxy_counts": dict(Counter(states.get(game, "unknown_metadata") for game in model.games)),
        "train_interactions": len(train), "validation_interactions": len(validation),
        "split_seeds": [42, 43],
        "als": {"factors": 64, "alpha": 10.0, "regularization": 0.1,
                "iterations": 20, "random_state": 42},
        "implicit_version": version("implicit"),
        "boosts": list(boosts), "zero_boost_rankings_preserved": True,
        "results": results.to_dict("records"),
    }
    (output_dir / "validation-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(results.to_string(index=False), flush=True)
    print(f"Saved proxy and validation results to {output_dir}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/steam-200k.csv"))
    parser.add_argument("--matches", type=Path,
                        default=Path("data/processed/experiment-005-step1/catalog-matches.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/experiment-005-step2"))
    args = parser.parse_args()
    try:
        run_experiment(args.data, args.matches, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
