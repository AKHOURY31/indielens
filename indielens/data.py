"""Read the public Steam 200K interactions dataset into a common schema."""
from pathlib import Path
import numpy as np
import pandas as pd
from .recommendation import GameLabel


def load_game_metadata(path: str | Path) -> dict[str, GameLabel]:
    """Load explicit game,label metadata; absent/blank labels remain unknown.

    The game key must match interaction IDs (Steam 200K currently uses titles).
    Do not derive AAA status from popularity, price, or absence of indie tags.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"game", "label"}.issubset(frame.columns):
        raise ValueError("metadata must contain game and label columns")

    # The line below creates an empty dictionnary and describes what it should contain
    labels: dict[str, GameLabel] = {}
    for row in frame[["game", "label"]].itertuples(index=False):
        game = row.game.strip()
        label = row.label.strip() or "unknown"
        if not game:
            raise ValueError("metadata game must not be blank")
        if label not in {"indie", "AAA", "unknown"}:
            raise ValueError(f"invalid metadata label for {game}: {label}")
        if game in labels and labels[game] != label:
            raise ValueError(f"conflicting metadata labels for {game}")
        labels[game] = label
    return labels


def load_steam200k(path: str | Path) -> pd.DataFrame:
    """Return unique user/game pairs with implicit weights from playtime.

    Steam 200K has no header: user_id, game_title, behavior, value, unused.
    'purchase' has value 1 regardless of playtime and must not be read as hours.
    A purchase with no play row receives a weak positive weight of 1.
    """
    frame = pd.read_csv(path, header=None, names=["user_id", "game", "behavior", "value", "unused"])
    frame = frame.drop(columns="unused")
    frame = frame[frame["behavior"].isin(["purchase", "play"])].copy()
    frame["user_id"] = frame["user_id"].astype(str)
    frame["game"] = frame["game"].astype(str).str.strip()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"])
    frame = frame[(frame["value"] >= 0) & (frame["game"] != "")]
    frame["hours"] = np.where(frame["behavior"].eq("play"), frame["value"], 0.0)
    # Aggregate duplicated rows, count purchases once, avoid treating purchases as playtime.
    group = frame.groupby(["user_id", "game"], as_index=False).agg(
        hours=("hours", "max"),
        purchased=("behavior", lambda s: (s == "purchase").any()),
    )
    group["weight"] = np.where(group["hours"] > 0, 1 + np.log1p(group["hours"]), 1.0)
    return group[["user_id", "game", "hours", "purchased", "weight"]]
