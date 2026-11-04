"""Match Steam 200K catalog titles to a local Steam Store metadata snapshot.

This command never trains a model or creates/reads an evaluation partition.
Matching evidence is not a verified indie or AAA classification.
"""
import argparse
from collections import Counter
'''Creates a file fingerprint from its contents. Saving this fingerprint lets us check whether a
later run used the same input file—even if its filename stayed unchanged.'''
from hashlib import sha256
import json
from pathlib import Path
'''Provides Unicode normalization tools. Some visually identical characters can have different 
internal representations; normalization helps compare them consistently.'''
import unicodedata

import pandas as pd

from .data import load_steam200k


METADATA_FIELDS = ["appid", "name", "developer", "publisher", "genres", "steamspy_tags"]
'''
game: original Steam 200K title.
normalized_title: the comparison version of that title.
match_status: matched, ambiguous, or unmatched.
review_reason: why review is needed.
catalog_title_count: number of distinct catalog titles sharing this normalized title.
metadata_match_count: number of metadata rows matching it.
*METADATA_FIELDS: unpacks the six field names into this list.
candidate_metadata, which stores the matching metadata records as JSON. 
This preserves alternatives when a match is ambiguous.'''
MATCH_FIELDS = [
    "game", "normalized_title", "match_status", "review_reason",
    "catalog_title_count", "metadata_match_count", *METADATA_FIELDS,
    "candidate_metadata",
]


def normalize_title(title: str) -> str:
    """Normalize canonical Unicode, case, and whitespace; retain punctuation.

    NFC avoids compatibility transformations such as turning superscripts into
    ordinary digits. Do not strip accents, trademark signs, or edition suffixes.

    We want equivalent character representations to match, while keeping meaningful differences such as:

    Game²       versus Game2
    Game Deluxe versus Game
    """
    title = unicodedata.normalize("NFC", title).casefold()
    return unicodedata.normalize("NFC", " ".join(title.split()))


def load_store_metadata(path: str | Path) -> pd.DataFrame:
    """Read evidence as strings, preserving literal names such as 'NA'.
    keep_default_na=False: prevents text such as "NA" from automatically becoming a missing 
    value. Empty CSV fields also remain empty strings."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = sorted(set(METADATA_FIELDS) - set(frame.columns)) # extra col in frame is fine
    if missing:
        raise ValueError(f"Steam metadata missing required columns: {', '.join(missing)}")
    # Keep duplicates: choosing the first row could attach the wrong App ID.
    # Two different Steam apps can share a name; choosing the first one would be unsafe.
    return frame


def match_catalog(titles, metadata: pd.DataFrame) -> pd.DataFrame:
    """One result per original title; reject collisions on either side.

    Ambiguous rows retain every candidate's evidence in a JSON cell for review.
    Original title keys are never replaced by normalized names or App IDs.
    """
    titles = sorted(set(titles))
    # Counts how many original catalog titles share each normalized name.
    '''For example:
    titles = ["GAME A", "Game A"]
    # Both normalize to "game a".

    catalog_counts
    # Counter({"game a": 2})'''
    catalog_counts = Counter(normalize_title(title) for title in titles)
    lookup = {} # Dict that will map each normalized metadata name to all corresponding metadata records
    # Sorting makes outputs independent of metadata input row order.
    # Selects the six evidence columns, then sorts rows by those columns in their listed order:
    # first appid, then name, and so on to resolve ties.
    evidence = metadata[METADATA_FIELDS].sort_values(METADATA_FIELDS, kind="stable")
    for record in evidence.to_dict("records"):
        key = normalize_title(record["name"])
        if key:
            '''Groups metadata records under their normalized names:
            - setdefault(key, []) creates an empty list if the key is absent, then returns the list associated with that key.
            - .append(record) adds this record to that list.'''
            lookup.setdefault(key, []).append(record)

    rows = [] # List that will hold our final matching-result rows.
    for title in titles:
        key = normalize_title(title)
        candidates = lookup.get(key, [])
        reasons = []
        if catalog_counts[key] > 1:
            reasons.append("catalog_title_collision")
        if len(candidates) > 1:
            reasons.append("duplicate_metadata_name")
        if not candidates:
            reasons.append("no_exact_normalized_match")
        if len(candidates) == 1 and not candidates[0]["appid"].strip():
            reasons.append("missing_appid")
        status = "unmatched" if not candidates else "ambiguous" if reasons else "matched"
        # Dictionary representing this catalog title’s matching result.
        row = {
            "game": title,
            "normalized_title": key,
            "match_status": status,
            "review_reason": ";".join(reasons),
            "catalog_title_count": catalog_counts[key],
            "metadata_match_count": len(candidates),
            **{field: "" for field in METADATA_FIELDS},
            "candidate_metadata": json.dumps(candidates, ensure_ascii=False, sort_keys=True),
        }
        if status == "matched":
            # add data to **{field: "" for field in METADATA_FIELDS},
            row.update(candidates[0])
        rows.append(row)
    return pd.DataFrame(rows, columns=MATCH_FIELDS)


def file_sha256(path: Path) -> str:
    '''Receives a file path and returns its SHA-256 fingerprint as a string.

    This lets us identify the exact input snapshot used.'''
    digest = sha256()

    '''Opens the file:
    - "r" means read.
    - "b" means binary: read raw bytes rather than decoding text.
    with automatically closes the file afterward.'''
    with path.open("rb") as source:
        """This is a compact way to repeatedly read 65,536 bytes, or 64 KiB.
        Here, iter(function, stop_value) keeps calling the function until its result equals the stop value.
        - The function reads the next block.
        - b"" is an empty byte string, returned when the file ends.
        Reading chunks avoids loading the entire file into memory."""
        for block in iter(lambda: source.read(65536), b""):
            # Adds each block’s bytes to the ongoing fingerprint calculation.
            digest.update(block)
    return digest.hexdigest()


def run_matching(interactions_path: Path, metadata_path: Path, output_dir: Path) -> dict:
    """Write deterministic matching evidence to a new output directory.

    Refuse an existing directory so reruns cannot overwrite review annotations.
    Only unique catalog titles are extracted from the interaction source; user
    identities, histories, holdout outcomes, and model scores are not reported.
    """
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {output_dir}")
    metadata = load_store_metadata(metadata_path)
    titles = load_steam200k(interactions_path)["game"].unique()
    matches = match_catalog(titles, metadata)
    counts = matches["match_status"].value_counts().to_dict()
    matched = int(counts.get("matched", 0))
    normalized_names = metadata["name"].map(normalize_title)
    name_counts = normalized_names[normalized_names.ne("")].value_counts()
    summary = {
        "inputs": {
            "steam200k": {"filename": interactions_path.name, "sha256": file_sha256(interactions_path)},
            "store_metadata": {"filename": metadata_path.name, "sha256": file_sha256(metadata_path)},
        },
        "normalization": "NFC, Unicode casefold, NFC, strip/collapse whitespace; preserve punctuation and accents",
        "acceptance": "exact normalized title, one original catalog key, one metadata row, nonblank appid",
        "metadata_columns": list(metadata.columns),
        "metadata_rows": len(metadata),
        "metadata_duplicate_name_groups": int((name_counts > 1).sum()),
        "catalog_titles": len(matches),
        "matched_titles": matched,
        "ambiguous_titles": int(counts.get("ambiguous", 0)),
        "unmatched_titles": int(counts.get("unmatched", 0)),
        "matching_coverage": matched / len(matches) if len(matches) else None,
        "classification": "not performed; matches and Indie tags are not verified labels",
        "examples": {
            status: matches.loc[matches["match_status"].eq(status), "game"].head(10).tolist()
            for status in ("matched", "ambiguous", "unmatched")
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    matches.to_csv(output_dir / "catalog-matches.csv", index=False, encoding="utf-8")
    matches.loc[matches["match_status"].ne("matched")].to_csv(
        output_dir / "matching-review.csv", index=False, encoding="utf-8",
    )
    duplicates = metadata[METADATA_FIELDS].copy()
    duplicates["normalized_title"] = normalized_names
    duplicates.loc[
        normalized_names.ne("") & normalized_names.duplicated(keep=False)
    ].sort_values(["normalized_title", *METADATA_FIELDS], kind="stable").to_csv(
        output_dir / "metadata-duplicate-names.csv", index=False, encoding="utf-8",
    )
    (output_dir / "matching-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/steam-200k.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/steam.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/experiment-005"))
    args = parser.parse_args()
    try:
        summary = run_matching(args.data, args.metadata, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
