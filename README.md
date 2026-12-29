# IndieLens 🎮

**Goal:** A reproducible, indie-aware video game recommendation system that learns from a user's play history.

## Milestone 1 — reproducible popularity baseline

The baseline counts **unique users per game** and recommends popular games not already seen. Its job is to give later collaborative filtering / PyTorch retrieval models a clear benchmark to beat. **It does not yet identify indie games.**

### Set up (PowerShell / Windows 11)

```powershell
cd path\to\indielens_starter
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,api]"
python -m pytest -q
```

If PowerShell execution policy blocks activation, you can use ` .\.venv\Scripts\python.exe -m pip install -e ".[dev,api]" ` and ` .\.venv\Scripts\python.exe -m pytest -q ` without activating.

### Get the data

1. Download `steam-200k.csv` from https://www.kaggle.com/datasets/tamber/steam-video-games (Kaggle account may be required).
2. Put it at `data/raw/steam-200k.csv`.
3. Run:

```powershell
python -m indielens.cli --data data/raw/steam-200k.csv --top-k 10
```

The repository deliberately does not redistribute external data.

To compare item-similarity and selected ALS recommendations for the same users,
alongside training histories and hidden validation games, run:

```powershell
.\.venv\Scripts\python.exe -m indielens.cli --data data/raw/steam-200k.csv --top-k 10 --inspect
```

Inspection selects users at the 25th, 50th, and 75th percentiles of training-history
length among validation users, without selecting by recommendation success.
Histories show at most 20 titles. Each model shows its own ranked recommendations
and validation hit or miss. The reserved test set is not evaluated.

### Data rules

- Dataset columns: `user_id, game, behavior, value, unused` (no header).
- `purchase` always has numeric value `1`; **never** treat that as an hour played.
- `play` value means hours played; repeated user/game records are merged.
- Hold out one random interaction for each user with >=2 unique games. Users with only one game remain in training. This split is **not chronological** because the data has no timestamps.
- Report **Recall@10** for held-out interactions, not prediction accuracy. Missing user-game pairs are unknown, not proven negatives.

### Roadmap

- [x] Clean Python packaging and tests
- [x] Offline Steam 200K loader and popularity baseline
- [x] Validate real dataset counts and baseline metrics
- [x] Item-based collaborative filtering
- [x] Implicit ALS matrix factorization and hyperparameter tuning
- [x] Steam metadata matching and Indie-tag proxy
- [x] Ranking policy with configurable indie promotion
- [x] Evaluate relevance vs Indie-tagged exposure tradeoffs
- [x] FastAPI inference backend
- [x] Offline ALS model serialization and loading
- [x] Docker containerization and local smoke tests
- [ ] GitHub Actions CI
- [ ] Final held-out test evaluation
- [ ] Cold-start and sparse-indie evaluation
- [ ] Google Cloud Run deployment (optional)
- [ ] PyTorch two-tower recommender (optional)
- [ ] FAISS retrieval benchmark (optional)
- [ ] Verified indie/AAA studio classification (optional)
- [ ] Steam import integration (optional)

### Project design decisions

- Train **offline** from a downloadable data snapshot. APIs are optional and cannot block progress.
- Keep user-game interactions in a generic schema so a music dataset could replace games later.
- Separate **predicted user preference** from **business/policy reranking** (indie preference).
- An indie tag is not reliable proof of independent development. Don't infer AAA from price or popularity alone.
- Use a second holdout or cross-validation for tuning before final reporting. Avoid evaluating many design choices against the same test set.

### First experiment notes

After running the CLI, record dataset dimensions, Recall@10, limitations, and at least three possible improvements in `reports/experiment-001.md`. Keep measured numbers here, not invented numbers.

### ALS validation tuning

Run the six planned combinations of factors (16, 32, 64) and observed-interaction
confidence alpha (1, 10), keeping regularization(= 0.1), iterations(= 20), and seeds(= 42) fixed:

```powershell
.\.venv\Scripts\python.exe -m indielens.tune_als
```

Results are saved after each configuration to `reports/experiment-003-results.csv`.
See `reports/experiment-003.md` for the measured comparison. The reserved test set
is not scored. The main CLI uses the selected ALS settings (64 factors, alpha 10),
which achieved validation Recall@10 of 0.4050. The class default remains 32 factors;
the CLI explicitly overrides it.

### Model-independent recommendation service and indie policy

`indielens.recommendation` defines `Candidate(game_id, relevance_score)` and a
`CandidateSource` protocol: an interface satisfied by any object with a
`candidates(user_id)` method. No inheritance is required. ALS and popularity
expose this interface; their existing `recommend(user_id, k)` methods still return
game IDs with the same ordering and fallback behavior. Item similarity retains
its existing implementation and evaluation unchanged.

`RecommendationService` accepts a candidate source, user histories, metadata,
and a nonnegative finite `indie_boost`. It excludes previously seen games and
calls the separate `rerank_indie` policy before selecting the top K. The policy
sorts by `relevance_score + indie_boost` for confirmed indie games, leaving AAA
and unknown scores unchanged. Candidate relevance scores remain the original
model scores. Equal adjusted scores preserve source order; zero boost preserves
the baseline order exactly. Unknown users keep the source's cold-start order
without boosting.

For offline evaluation, pass **training history only** to the service. ALS returns
all unseen training-catalog games, including negative-score games, before policy
reranking. A future PyTorch two-tower model only needs to implement the same
candidate interface. Its score scale may differ, so select its boost using
validation rather than copying an ALS boost. Retrieving a limited candidate pool
also changes the evaluation protocol and must be reported explicitly.

There are no FastAPI endpoints yet. When added, endpoints should call the injected
service's `recommend` or `recommend_candidates` method. Model loading, training,
and candidate generation belong outside endpoint handlers.

Supply a local UTF-8 CSV with `game,label` columns using the exact game keys from
interactions. Allowed labels are `indie`, `AAA`, and `unknown`; trim surrounding
whitespace. Blank labels and absent games are unknown. Invalid labels, blank game
keys, and conflicting duplicate labels are rejected. Neither popularity, price,
nor a missing indie tag establishes AAA status. Labels should come from reviewed
metadata rather than recommendation outcomes.

```powershell
.\.venv\Scripts\python.exe -m indielens.cli --metadata data/game-labels.csv --indie-boost 0.1 --top-k 10
```

The boost is in the model's score units; `0.1` here is an example, not a tuned
setting. Without `--metadata`, every game is unknown and even a positive boost
has no effect. The CLI reports baseline and reranked validation Recall@K and the
indie, AAA, and unknown shares of recommendation slots. All returned slots count
in the denominator, including unknowns; short lists contribute their actual
length. With no returned recommendations, exposure is undefined (`nan`). Known
metadata coverage counts explicit indie or AAA labels in the training catalog.
The seed-42 test reservation and seed-43 validation split are unchanged. No test
contents are inspected, scored, or used to choose the boost.

### Using a different interaction dataset

`load_steam200k` and the CLI's current input format are specific to Steam 200K.
The models themselves consume `user_id` and `game` columns, with one distinct
user/game pair representing a positive interaction. ALS uses binary interactions;
the Steam loader's playtime weights are not used by ALS. A newer Steam dataset
with the same schema can use the existing loader. A different schema or source
needs a loader that produces this shared table and defines what counts as an
interaction. Game metadata alone cannot train these collaborative models.

Currently titles serve as game IDs to preserve the existing experiment. For new
sources, prefer stable string IDs (for example a namespaced source ID), keep
display titles separately, and use the same IDs in interactions, history,
candidates, and metadata. Combining sources requires an explicit identity mapping;
matching titles alone is unreliable. No ID migration is performed here.
Refit the model on new training interactions to learn new users and games; adding
metadata alone does not make an unseen game recommendable by ALS. The current
random holdout can be reused, but timestamped sources may warrant a separate,
explicitly documented chronological evaluation.

### Experiment 005, Step 1: offline catalog metadata matching

Keep Steam 200K interactions in `data/raw/steam-200k.csv`. Separately place
`steam.csv` from [Nik Davis's Steam Store Games dataset](https://www.kaggle.com/datasets/nikdavis/steam-store-games)
in `data/raw/steam.csv`. Both inputs are local snapshots: the command needs no
external API, does not train models, and does not create or inspect split partitions.
Steam 200K remains the only interaction source. The store file is metadata only.

```powershell
.\.venv\Scripts\python.exe -m indielens.match_metadata --data data/raw/steam-200k.csv --metadata data/raw/steam.csv --output-dir data/processed/experiment-005-step1
```

The matcher verifies the presence of `appid`, `name`, `developer`, `publisher`,
`genres`, and `steamspy_tags`. It uses NFC Unicode normalization, case folding,
and whitespace trimming/collapsing. It preserves punctuation, accents, trademark
symbols, and edition names. It accepts only exact normalized names with one
original catalog key and one metadata row with a nonblank App ID. Duplicates on
either side require review; unmatched names receive no fuzzy match. Original
Steam 200K titles remain model identifiers.

The output directory contains:

- `catalog-matches.csv`: one row per original catalog title, status, match counts,
  accepted evidence fields, and all candidate metadata in a JSON cell.
- `matching-review.csv`: ambiguous and unmatched titles with review reasons.
- `metadata-duplicate-names.csv`: all duplicate normalized names in the store
  metadata, including names not present in Steam 200K. (metadata-duplicate-names.csv contains all rows from steam.csv whose normalized name appears more than once.)
- `matching-summary.json`: input SHA-256 fingerprints, inspected columns, counts,
  coverage, methodology, and deterministic examples.

Outputs are deterministic for the same inputs and code. Existing output directories
are refused to protect review work; use a new `--output-dir` for each rerun.
Raw datasets and `data/processed/` outputs are excluded from Git. This project
does not redistribute the downloaded metadata or full matching evidence.

**Matching is not classification.** An exact title match or Indie tag does not
verify independence or AAA status. This step exports no labels and overwrites no
reviewed labels. Classification, label overrides, and boost comparisons belong to
the following steps. Measured matching results and limitations are recorded in
[experiment-005.md](reports/experiment-005.md).

### Experiment 005, Step 2: Steam Indie-tag discovery proxy

Step 2 uses a transparent Steam genre/tag proxy rather than verified independent
studio labels. It reads the **existing** Step 1 `catalog-matches.csv`; matching is
not rerun and `steam.csv` is not read again. Run:

```powershell
.\.venv\Scripts\python.exe -u -m indielens.evaluate_indie_proxy --matches data/processed/experiment-005-step1/catalog-matches.csv --output-dir data/processed/experiment-005-step2
```

Only `match_status=matched` rows can supply evidence. Split `genres` and
`steamspy_tags` on semicolons, trim each token, and compare case-insensitively to
the entire token `Indie`. `NotIndie`, `Indie-like`, and `Indie Games` do not match.
The compact `steam-indie-proxy.csv` keeps original game IDs and three states:

- `indie_tagged`: either field contains the Indie token; `indie_tagged=true`.
- `not_indie_tagged`: matched metadata has tag/genre evidence but no Indie token;
  `indie_tagged=false`. This does not assert anything about studio ownership.
- `unknown_metadata`: unmatched, ambiguous, or both evidence fields empty.
  The boolean cell is blank, rather than false. Missing artifact entries also
  count as unknown when measuring exposure.

`RecommendationService(..., boosted_games=tagged_game_ids)` boosts only the explicit
promotion set. Its existing `labels` argument and reviewed-label loader remain
available for a future verified-label v2. No proxy state is translated into an
indie or AAA studio label, and no reviewed files are overwritten. Without an
explicit promotion set, reviewed-label ranking works as before. Unknown users
retain the existing unboosted fallback behavior.

The command fits the original 64-factor, alpha-10 ALS baseline once on Steam
200K training interactions. Regularization 0.1, 20 iterations, random state 42,
and split seeds 42/43 are unchanged. It reuses that model and each user's candidate
scores for the fixed boosts `0, 0.025, 0.05, 0.1, 0.2`; no new recommender or
hyperparameter tuning is added. The reserved test partition is discarded after
reservation and never inspected or evaluated. Popularity and item similarity are
not retrained by this command.

`validation-results.csv` and `validation-summary.json` record Recall@10, proxy
state exposure@10, separate title-matching coverage, state counts, configuration,
and input fingerprints. Exposure counts all returned slots, including unknowns,
without discounting rank. Zero boost is checked against baseline candidate order
for every validation user. Existing output directories are refused; use a fresh
directory for a rerun. Generated files stay in the ignored `data/processed/` tree.

These are validation results for a Steam-tag discovery policy, not evidence of
independent-studio discovery or final test performance. See the Experiment 005
report for measured recall/exposure tradeoffs and metadata-coverage limitations.

Measured on 5,217 validation users: boost 0 reproduces Recall@10 **0.405022**
and tagged exposure **15.55%**. Boost 0.025 yields recall **0.404447** and tagged
exposure **22.59%**; larger tested boosts increase exposure with further recall
loss. No default boost is changed. The proxy artifact contains 1,459 tagged,
778 matched untagged, and 2,916 unknown-metadata catalog titles. These counts
describe tag availability, not verified independent studios or AAA classifications.

### Experiment 006: local FastAPI inference backend

Install the API and test dependencies into the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,api]"
```

Export a development inference bundle **offline**, using the existing Steam 200K
input and the saved Experiment 005 tag proxy:

```powershell
.\.venv\Scripts\python.exe -m indielens.export_model --data data/raw/steam-200k.csv --proxy data/processed/experiment-005-step2/steam-indie-proxy.csv --output-dir data/processed/experiment-006
```

This command fits ALS once on the original **training partition only**, keeping
factors 64, alpha 10, regularization 0.1, iterations 20, random state 42, and split
seeds 42/43. It discards the reserved test partition without inspecting or scoring
it. The store metadata is never a source of training interactions. Existing output
directories are refused: choose another `--output-dir` for a new export.

The bundle has three files:

- `factors.npz`: numeric user/item factor arrays, loaded with `allow_pickle=False`.
- `catalog.json`: ordered user/game IDs (positions map to factor rows), seen-game
  indices, ordered training popularity counts, and Steam Indie-tag proxy states.
- `manifest.json`: format version, model settings, split seeds, source SHA-256
  fingerprints, dimensions, library versions, and bundle file checksums.

Use bundles created by this exporter in a trusted local directory. Pickle is not
used. Checksums detect corrupt or accidentally mixed files; they do not prove
who created a bundle. Artifacts contain user histories and stay in the ignored
`data/processed/` directory, along with the source datasets.

Start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn indielens.api:app --host 127.0.0.1 --port 8000
```

For a different export directory, set this before starting the process:

```powershell
$env:INDIELENS_ARTIFACT_DIR = "data/processed/my-inference-bundle"
```

Artifacts load once during FastAPI startup, once per worker process. No model is
trained at startup or inside request handlers, and requests do not read raw CSVs.
Restart the process to load a new bundle. The recommendation service applies a
per-call boost without changing shared defaults or another request's settings.
The local API uses one BLAS thread for the existing small vector calculations.

Example PowerShell requests (run in another terminal):

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/33755449?top_k=10&indie_boost=0.025" | ConvertTo-Json -Depth 6
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/33755449?top_k=10&indie_boost=0" | ConvertTo-Json -Depth 6
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/new-user?top_k=5" | ConvertTo-Json -Depth 6
```

Interactive API documentation is at `http://127.0.0.1:8000/docs`.

- `GET /health` returns 200 when inference artifacts are loaded, or 503 otherwise.
- `GET /recommendations/{user_id}` accepts `top_k` (integer 1–100, default 10) and
  `indie_boost` (finite and nonnegative, default **0.025**, provisional). Zero
  reproduces baseline ranking. Invalid parameters return 422. Missing or invalid
  artifacts produce 503 and never trigger training; export and restart to recover.
- Unknown users receive the existing **unboosted popularity fallback**, with
  `fallback_used=true` and `applied_indie_boost=0`. Known users exclude their
  exported training history. Lists can contain fewer than `top_k` games if the
  eligible catalog is smaller, including an empty list when all games are seen.

Each returned item includes `game_id`, one-based `rank`, original `relevance_score`,
`proxy_state`, and `adjusted_ranking_score`. For known users, `score_type` is
`als_dot_product`: these relevance scores can be negative and **are not
probabilities**. Only `indie_tagged` games receive the requested additive bonus.
For unknown users, `score_type=popularity_unique_user_count` identifies scores as
training popularity counts rather than ALS predictions. The response also records
the bundle's `model_id`, requested boost, effective boost, and fallback status.
Steam tags remain a discovery proxy, without any claim about studio ownership.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

See [experiment-006.md](reports/experiment-006.md) for architecture, artifact checks,
and verification results. Docker and cloud deployment are not part of this step.
