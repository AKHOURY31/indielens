# Experiment 005 — Catalog metadata enrichment

Date: 03/11/2026

## Scope and status

Step 1 (metadata matching) is implemented and measured. Step 2 now uses the Steam
Indie genre/tag as a transparent discovery proxy, superseding the initial plan
to require verified studio labels for this experiment. No indie/AAA studio
verification is performed. Step 1 matching measurements below remain unchanged;
Step 2 methodology and validation results are recorded separately below.

Steam 200K is the sole source of user/game interactions. The store snapshot is
used only for title matching and supporting metadata evidence. No models are
trained by the Step 1 matching command. No split is generated, no reserved test partition is
accessed, and no validation or test outcomes are used for title matching. Catalog
titles are extracted from the source catalog as requested, not from holdout results.

## Local data sources and inspected schema

- Interactions: [Steam 200K, Tamber](https://www.kaggle.com/datasets/tamber/steam-video-games),
  stored locally as `data/raw/steam-200k.csv`.
- Metadata: [Steam Store Games, Nik Davis](https://www.kaggle.com/datasets/nikdavis/steam-store-games),
  stored locally as `data/raw/steam.csv`. The dataset author's
  [collection write-up](https://nik-davis.github.io/posts/2019/steam-data-collection/)
  documents the underlying Steam/SteamSpy collection process. Reproduction uses
  the downloaded snapshot and requires no API calls.

The local metadata has 27,075 rows and 18 columns:

```text
appid, name, release_date, english, developer, publisher, platforms,
required_age, categories, genres, steamspy_tags, achievements,
positive_ratings, negative_ratings, average_playtime, median_playtime,
owners, price
```

All six requested evidence fields are available: `appid`, `name`, `developer`,
`publisher`, `genres`, and `steamspy_tags`. No CSV input is missing for Step 1.
Inspection found no duplicate App IDs and no names empty after normalization.

Input SHA-256 fingerprints identify the actual snapshots used:

```text
steam-200k.csv
2464a568e9b6b007d13d34e2e3a6c8de00e5e7443f4913155f365aaa328c2874

steam.csv
783087562c9bab27faf7c4c1c8040269489ab2fc2054549971be01eb6c007f99
```

## Matching methodology

Extract the distinct `game` values produced by the existing Steam 200K loader.
Keep these original strings as model identifiers. A separate matching key applies:

1. NFC canonical Unicode normalization.
2. Unicode case folding followed by NFC again.
3. Trim leading/trailing whitespace and collapse internal whitespace to one space.

NFC deliberately avoids compatibility normalization of superscripts and similar
characters. Punctuation, accents, trademark signs, subtitles, demo markers, and
edition suffixes remain significant. No fuzzy, substring, developer/publisher,
or popularity-based matching is attempted.

Accept a match only when its normalized key belongs to one original catalog title,
matches exactly one metadata row, and that row has a nonblank App ID. Even repeated
identical metadata rows require review. Multiple catalog titles collapsing to one
key are also flagged rather than merged. Missing exact matches are unmatched.

For accepted matches, preserve App ID, name, developer, publisher, genres, and tags.
For ambiguous matches, leave accepted evidence columns blank and preserve every
candidate's evidence in `candidate_metadata` as JSON. Each catalog row includes
the original title, normalized key, status, counts, and review reason.

## Measured matching results

| Outcome | Catalog titles | Share of 5,153 |
|---|---:|---:|
| Accepted unambiguous normalized matches | 2,237 | 43.41% |
| Ambiguous, requiring review | 8 | 0.16% |
| Unmatched, requiring review | 2,908 | 56.43% |
| Total unique Steam 200K titles | 5,153 | 100.00% |

The metadata contains 62 duplicate normalized-name groups overall. Eight catalog
titles encounter duplicate metadata names; no catalog-title normalization
collisions were observed among the eight ambiguities:

| Catalog title | Candidate metadata rows |
|---|---:|
| Alter Ego | 2 |
| Dark Matter | 3 |
| Dodge | 2 |
| Escape | 2 |
| Light | 2 |
| RUSH | 2 |
| RefleX | 2 |
| Taxi | 2 |

Deterministic unmatched examples (alphabetical): `007 Legends`,
`1... 2... 3... KICK IT! (Drop That Beat Like an Ugly Baby)`,
`12 Labours of Hercules II The Cretan Bull`,
`12 Labours of Hercules III Girl Power`, and `16 Bit Arena`.
No reason for these misses is asserted without individual review. Title-format
differences and differences between snapshot catalogs may contribute, but exact
matching alone cannot establish why a particular title is absent.

**43.41% is matching coverage, not verified classification coverage.** Genres,
tags, developer, and publisher are evidence only. An Indie tag does not confirm
independent development, developer equal to publisher is not proof of independence,
and absence of an Indie tag is never evidence of AAA status. No indie/AAA labels
are assigned in Step 1, and no manual labels are overwritten.

## Reproduction and local artifacts

```powershell
.\.venv\Scripts\python.exe -m indielens.match_metadata --data data/raw/steam-200k.csv --metadata data/raw/steam.csv --output-dir data/processed/experiment-005-step1
.\.venv\Scripts\python.exe -m pytest -q
```

`catalog-matches.csv` contains the complete catalog evidence;
`matching-review.csv` contains the ambiguous/unmatched subset;
`metadata-duplicate-names.csv` lists all duplicate store names;
`matching-summary.json` records counts, source hashes, schema, rules, and examples.
Outputs are sorted and have no runtime timestamps, making them reproducible.
Existing output directories are refused to protect review annotations. Use a new
directory for another run rather than deleting reviewed work.

Raw datasets and generated evidence stay outside Git via `.gitignore`; this report
contains only aggregate measurements and a few title examples. The project does
not redistribute either dataset. Source licensing must be checked separately
before any future redistribution of downloaded or derived records.

## Tests and remaining work

Final verification: **44 tests passed** (29 existing tests and 15 new matching
test cases). The local datasets and generated output directory are ignored by Git.

Tests cover Unicode/case/whitespace normalization, preservation of distinguishing
characters, unique matches, duplicate metadata rows/names, catalog-key collisions,
unmatched titles, missing App IDs, required metadata columns, literal `NA` names,
input-order independence, deterministic output, and refusal to overwrite outputs.
The existing tests, including boost-zero compatibility and metadata-label
validation, remain unchanged.

Step 1 alone measures matching, not reranking. The simplified Step 2 below uses
tag-derived proxy states, not `game,label` studio classifications. Reviewed
indie/AAA labels and manual overrides remain a possible future v2 pathway.

## Step 2 — Steam Indie-tag discovery proxy

Date: 04/11/2026

### Proxy policy and processed artifact

Read the saved `data/processed/experiment-005-step1/catalog-matches.csv` directly.
No matching is rerun and the raw store file is not reloaded. For unambiguously
matched rows, split `genres` and `steamspy_tags` on semicolons, strip token
whitespace, and compare case-insensitively to the exact token `Indie`.
Substring matches such as `NotIndie`, `Indie-like`, and `Indie Games` are rejected.

The artifact `steam-indie-proxy.csv` contains original Steam 200K title keys,
`state`, and an `indie_tagged` boolean representation. It uses these three states:

| State | Meaning | indie_tagged field | Catalog titles |
|---|---|---|---:|
| indie_tagged | Accepted match; Indie token in either evidence field | true | 1,459 |
| not_indie_tagged | Accepted match with populated evidence, without Indie token | false | 778 |
| unknown_metadata | Unmatched, ambiguous, or both evidence fields blank | blank | 2,916 |

No accepted matches in this snapshot have both evidence fields blank. Thus the
2,916 unknown titles comprise the existing 2,908 unmatched and 8 ambiguous titles.
Title matching coverage stays **2,237/5,153 = 43.41%**. The tag-positive count is
not verified classification coverage. Missing proxy entries are treated as unknown
for exposure measurement, never as negative examples or AAA games.

### Recommendation integration and validation protocol

The existing service accepts an optional `boosted_games` set. This proxy supplies
only IDs with `state=indie_tagged`. It does not translate them into reviewed indie
labels. Candidate relevance scores, seen-game filtering, stable ordering, and
unknown-user fallback are preserved. The original reviewed-label pathway remains
available when no explicit promotion set is supplied. An explicitly empty set
promotes nothing; reviewed labels and manual files are never overwritten.

The repository has no saved ALS factors. Reconstruct the unchanged baseline once
from Steam 200K training interactions, then reuse it across the predefined boosts
`0, 0.025, 0.05, 0.1, 0.2`. No extra recommender is trained and there is no fit per
boost. Settings remain factors 64, alpha 10, regularization 0.1, iterations 20,
random state 42, and split seeds 42/43. The reserved partition is discarded after
the original reservation split without inspection, counting, scoring, or tuning.

The evaluator caches only one user's complete candidate list at a time, so all
boosts share identical relevance scores without storing a full user/game score
matrix. The policy still executes through `RecommendationService`. Zero-boost
rankings are checked against the unboosted candidate order for every validation
user. Recall and exposure are computed from the same returned top-10 lists.
Recall has the existing leave-one-out meaning. Exposure is a fraction of returned
slots, with unknowns included and without rank discounting.

### Reproduction

```powershell
.\.venv\Scripts\python.exe -u -m indielens.evaluate_indie_proxy --matches data/processed/experiment-005-step1/catalog-matches.csv --output-dir data/processed/experiment-005-step2
.\.venv\Scripts\python.exe -m pytest -q
```

The new output directory contains `steam-indie-proxy.csv`, `validation-results.csv`,
and `validation-summary.json`. Full-precision metrics, slot/hit counts, input
fingerprints, configuration, proxy counts, and separate matching coverage are
saved there. Existing directories are refused to protect previous work. All
generated artifacts remain in the ignored `data/processed/` tree.

### Measured validation results

The single baseline fit used 116,891 training interactions and a 5,109-game
training catalog; all runs used the same 5,217 validation users and returned
52,170 recommendation slots. The training catalog contains 1,449 tagged games,
772 matched untagged games, and 2,888 games with unknown metadata. This differs
from full-catalog counts because games absent from training cannot be recommended.
The installed ALS library is `implicit==0.7.3`.

| Boost | Validation hits | Recall@10 | Indie-tagged exposure@10 | Not-indie-tagged exposure@10 | Unknown-metadata exposure@10 |
|---|---:|---:|---:|---:|---:|
| 0 | 2,113 | 0.405022 | 15.55% | 27.87% | 56.58% |
| 0.025 | 2,110 | 0.404447 | 22.59% | 25.55% | 51.86% |
| 0.05 | 2,092 | 0.400997 | 29.62% | 23.09% | 47.29% |
| 0.1 | 2,054 | 0.393713 | 42.17% | 19.00% | 38.83% |
| 0.2 | 1,924 | 0.368794 | 61.22% | 12.66% | 26.12% |

Boost zero reproduces the existing 2,113 hits and 0.405022 validation recall.
Every positive tested boost increases tagged exposure and decreases recall on
this split. At 0.025, tagged exposure gains approximately 7.04 percentage points
while recall loses 3 hits, or approximately 0.058 percentage points. At 0.2,
recall loses 189 hits, with a substantially larger relevance tradeoff. These
measurements do not establish statistical significance or an optimal boost.
No production default is changed; the existing service still defaults to zero.

Matching coverage (43.41%) is a property of catalog enrichment, while exposure
is a property of returned recommendations. They have different denominators.
Positive boosts also reduce exposure for unknown-metadata titles: incomplete
matching can disadvantage games whose tags are unavailable. This is a coverage
limitation, not evidence that unknown titles lack indie characteristics. Steam's
genre/tag proxy measures tagged-game discovery and does not verify ownership,
funding, creative control, or AAA status. These validation comparisons are policy
exploration, not an independent final test estimate or a user-satisfaction study.

### Step 2 verification

**60 tests passed**: all 44 existing cases plus 16 proxy cases. New tests cover
exact semicolon token parsing, case and whitespace, substring rejection,
genre/tag alternatives, missing evidence, ambiguous/unmatched rows even when
they contain Indie text, preserved title identifiers, invalid proxy states,
duplicate IDs, zero boost, exclusion of played games at a positive boost,
unmodified relevance scores, reviewed-label compatibility, explicit empty
promotion sets, metrics, and candidate reuse. The runner test asserts unchanged
hyperparameters, exactly one fit, seeds 42/43, unchanged Step 1 input bytes,
and no inspection of the reserved partition.
