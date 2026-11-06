"""Model-independent candidates, ranking policy, and recommendation service (coordinates the
steps needed to produce recommendations)"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass # Tool that saves us from writing repetitive code when creating a class
                                  # that mainly stores data (decorator)
from math import isfinite
''' Two tools for describing our code:
- Literal: describes a fixed set of allowed values.
- Protocol: describes which methods an object needs to provide.'''
from typing import Literal, Protocol


GameLabel = Literal["indie", "AAA", "unknown"]

'''
@dataclass applies a decorator to the class below it. It automatically writes some 
repetitive code for us, particularly the constructor.
For example, it lets us create an object like this:
candidate = Candidate("Hollow Knight", 0.7)
It also generates a readable representation and field-based equality comparisons.

frozen=True prevents normal reassignment of fields: candidate.relevance_score = 1.0  # Raises an error'''
@dataclass(frozen=True) 
class Candidate:
    """A catalog identifier and the model's unmodified relevance score (before indie bonus)."""

    game_id: str # String identifying the game (game title for now)
    relevance_score: float # Model's numerical estimate of relevance

'''
CandidateSouce is a protocol: Any object providing these methods can be used here
The model does not need to inherit from CandidateSource. It only needs to implement the 
required method.'''
class CandidateSource(Protocol): 
    """ Defines an interface: it describes what a candidate-producing object must be able to do:
    Return unique, finite-scored candidates in baseline recommendation order.

    Return the full eligible catalog for exact reranking. A future retrieval
    model may return a smaller pool, but that changes the evaluation protocol.
    Equal adjusted scores retain the source's ordering.
    """

    def candidates(self, user_id: str) -> list[Candidate]: ...
    # ... is a placeholder. The actual model supplies the implementation.


def validate_indie_boost(indie_boost: float) -> None:
    if not isfinite(indie_boost) or indie_boost < 0:
        raise ValueError("indie_boost must be finite and nonnegative")


def rerank_indie(
    candidates: Sequence[Candidate],
    labels: Mapping[str, GameLabel],
    indie_boost: float = 0.0,
    *,
    boosted_games: set[str] | None = None,
) -> list[Candidate]:
    """Boost reviewed indie labels, or an explicitly supplied promotion set.

    The promotion set supports discovery proxies without assigning studio labels.
    Model relevance scores are preserved in either pathway.
    """
    validate_indie_boost(indie_boost)
    if indie_boost == 0:
        return list(candidates)
    return sorted(
        candidates,
        #The minus sign makes higher adjusted scores appear first
        key=lambda candidate: -(
            candidate.relevance_score
            + (indie_boost if (
                candidate.game_id in boosted_games if boosted_games is not None
                else labels.get(candidate.game_id, "unknown") == "indie"
            ) else 0)
        ),
    )

# Line 53: Defines the class coordinating candidate generation, filtering, and reranking.
class RecommendationService:
    """Apply history filtering and indie policy to any candidate source.

    Supply training history only during offline validation. Unknown users keep
    the source's cold-start ordering, without an indie bonus.
    """

    def __init__(
        self,
        source: CandidateSource,
        seen: Mapping[str, set[str]],
        # A label mapping or no value. If the caller omits this arg, use None
        # It let's us create a service without metadata
        labels: Mapping[str, GameLabel] | None = None,
        indie_boost: float = 0.0,
        *,
        boosted_games: set[str] | None = None,
    ):
        validate_indie_boost(indie_boost)
        self.source = source
        self.seen = {str(user): set(games) for user, games in seen.items()}
        self.labels = dict(labels or {})
        self.indie_boost = indie_boost
        self.boosted_games = set(boosted_games) if boosted_games is not None else None

    def recommend_candidates(
        self, user_id: str, k: int = 10, *, indie_boost: float | None = None,
    ) -> list[Candidate]:
        if k < 1:
            raise ValueError("k must be positive")
        requested_boost = self.indie_boost if indie_boost is None else indie_boost
        validate_indie_boost(requested_boost)
        user_id = str(user_id)
        seen = self.seen.get(user_id, set())
        candidates = [
            candidate for candidate in self.source.candidates(user_id)
            if candidate.game_id not in seen and isfinite(candidate.relevance_score)
        ]
        # If the user has never played a game, fallback to popularity recommender
        boost = requested_boost if user_id in self.seen else 0.0
        return rerank_indie(
            candidates, self.labels, boost, boosted_games=self.boosted_games,
        )[:k]

    def recommend(self, user_id: str, k: int = 10) -> list[str]:
        """Keep the existing game-ID-list interface used by evaluation."""
        return [candidate.game_id for candidate in self.recommend_candidates(user_id, k)]
