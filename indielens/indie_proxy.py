"""Steam Indie-token discovery proxy from saved Step 1 matches, not studio labels."""
from pathlib import Path
from typing import Literal

import pandas as pd


ProxyState = Literal["indie_tagged", "not_indie_tagged", "unknown_metadata"]
PROXY_STATES = ("indie_tagged", "not_indie_tagged", "unknown_metadata")


def has_indie_token(value: str) -> bool:
    """Match an entire semicolon-separated token, never a substring."""
    return any(token.strip().casefold() == "indie" for token in value.split(";"))


def proxy_from_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Keep original IDs; only accepted matches can supply tag evidence.

    Both evidence fields blank means unavailable metadata, even for a match.
    A matched row with at least one populated field but no Indie token is
    not_indie_tagged, which implies nothing about studio ownership or AAA status.
    """
    required = {"game", "match_status", "genres", "steamspy_tags"}
    missing = sorted(required - set(matches.columns))
    if missing:
        raise ValueError(f"Step 1 artifact missing columns: {', '.join(missing)}")
    if matches["game"].isna().any() or matches["game"].str.strip().eq("").any():
        raise ValueError("Step 1 game identifiers must not be blank")
    if matches["game"].duplicated().any():
        raise ValueError("Step 1 game identifiers must be unique")
    if not matches["match_status"].isin(["matched", "ambiguous", "unmatched"]).all():
        raise ValueError("invalid Step 1 match_status")
    rows = []
    for row in matches.sort_values("game", kind="stable").itertuples(index=False):
        genres = "" if pd.isna(row.genres) else row.genres
        tags = "" if pd.isna(row.steamspy_tags) else row.steamspy_tags
        state = "unknown_metadata"
        if row.match_status == "matched" and (genres.strip() or tags.strip()):
            state = "indie_tagged" if has_indie_token(genres) or has_indie_token(tags) else "not_indie_tagged"
        rows.append({
            "game": row.game, "state": state,
            "indie_tagged": "" if state == "unknown_metadata" else str(state == "indie_tagged").lower(),
        })
    return pd.DataFrame(rows, columns=["game", "state", "indie_tagged"])


def load_proxy_states(path: str | Path) -> dict[str, ProxyState]:
    """Load proxy states independently from the reviewed game,label loader."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"game", "state"}.issubset(frame.columns):
        raise ValueError("proxy CSV must contain game and state columns")
    if frame["game"].str.strip().eq("").any() or frame["game"].duplicated().any():
        raise ValueError("proxy game identifiers must be nonblank and unique")
    if not frame["state"].isin(PROXY_STATES).all():
        raise ValueError("invalid proxy state; expected Steam tag states, not studio labels")
    return dict(zip(frame["game"], frame["state"]))
