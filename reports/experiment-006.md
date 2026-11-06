# Experiment 006 — Minimal FastAPI inference backend

Date: 06/11/2026

## Objective and architecture

Serve the existing ALS + Steam Indie-tag recommendation pipeline over HTTP.
Algorithms, catalog identifiers, title matches, proxy states, and Experiment
003–005 reports are preserved. No Docker, cloud deployment, frontend, or additional
recommender is introduced.

The offline export command calls `ImplicitALSRecommender.fit` once. The inference
loader reconstructs the same model's inference attributes from saved state and
reuses its existing `candidates` method and popularity fallback without fitting.
`InferenceBackend` calls `RecommendationService` and formats the response. API
handlers call the backend; they never access ALS factors or training methods.

The service gains an optional per-call boost in `recommend_candidates`. Existing
calls keep the same defaults. The override uses a local value, so the API can
share one service without mutating boost configuration between requests.

FastAPI's [lifespan mechanism](https://fastapi.tiangolo.com/advanced/events/) loads
the artifact bundle once at startup per worker. Importing the API module does not
load artifacts or train a model. One BLAS thread is used for small vector products
throughout the app's lifespan. Data is not reloaded from CSVs inside HTTP requests.

## Offline export and artifact format

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,api]"
.\.venv\Scripts\python.exe -m indielens.export_model --data data/raw/steam-200k.csv --proxy data/processed/experiment-005-step2/steam-indie-proxy.csv --output-dir data/processed/experiment-006
```

Steam 200K remains the only interaction source. Preserve the original seed-42
test reservation, discard that partition without inspecting it, then use seed 43
to obtain training and validation. Fit on **training only**, with factors 64,
alpha 10, regularization 0.1, iterations 20, random state 42, and ALS/BLAS threads 1.
Neither validation nor test interactions are added back to training. Proxy data
comes directly from Experiment 005's saved CSV, without rematching or reclassification.

The export writes a fresh directory and refuses overwrite:

| File | Contents |
|---|---|
| factors.npz | Numeric user/item factor arrays, preserving dtype |
| catalog.json | Ordered users/games, seen-game indices per user, ordered popularity entries, proxy states for the training catalog |
| manifest.json | Format version, model type/settings, split seeds, dimensions, input fingerprints, library versions, artifact checksums |

The index of each user/game in its ordered list maps to the corresponding factor
row. The loader rebuilds the existing model's lookup dictionaries and binary CSR
history from those mappings. Popularity counts and their original order are saved
explicitly, preserving fallback tie-breaking without fitting at startup.

No pickle is written or loaded. NumPy loading uses `allow_pickle=False` and rejects
object arrays, invalid dimensions, nonfloating factors, and nonfinite factors.
The loader checks format version, partition/seeds, checksums, identifiers, history
indices, popularity coverage, and proxy states. Use locally exported artifacts:
checksums detect corruption and mixed files but do not authenticate the publisher.
Raw datasets, exported factors, and saved user histories remain excluded from Git
through the existing `data/processed/` rule.

## HTTP interface

```powershell
.\.venv\Scripts\python.exe -m uvicorn indielens.api:app --host 127.0.0.1 --port 8000
```

The default bundle directory is `data/processed/experiment-006`. Set
`INDIELENS_ARTIFACT_DIR` before startup to choose another bundle. Restart after
exporting a replacement. Automatic retraining/reloading is deliberately absent.

`GET /health` reports 200 with `status=ok`, `artifacts_loaded=true`, and a bundle
ID when ready. If artifacts are missing or fail validation, the app stays alive
but reports 503 with `status=not_ready`. Recommendations also return 503 and tell
the caller to export artifacts and restart; training is never a recovery action.

`GET /recommendations/{user_id}` accepts:

- `top_k`: integer 1–100, default 10.
- `indie_boost`: finite and nonnegative, default **0.025**, provisional.
- User IDs are nonblank strings without whitespace, up to 128 characters.

Invalid parameters return 422 using FastAPI's request validation. Known users
receive the service's ranking excluding their saved training histories. Boost 0
reproduces original ALS ordering. Unknown IDs return 200 with the existing
unboosted popularity fallback, `fallback_used=true`, and `applied_indie_boost=0`.
An exhausted eligible catalog returns a shorter list or an empty list.

The response includes user ID, model ID, requested K/boost, effective boost,
fallback flag, score type, and recommendation items. Each item has original game
ID, rank starting at 1, original relevance score, proxy state, and adjusted ranking
score. For known users the score type is `als_dot_product`; scores may be negative
and are **not probabilities**. For fallback the type is
`popularity_unique_user_count`; its relevance values are training popularity counts.
No fallback indie bonus is applied. Proxy labels never imply studio verification.

Example requests:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/33755449?top_k=10&indie_boost=0" | ConvertTo-Json -Depth 6
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/33755449?top_k=10&indie_boost=0.025" | ConvertTo-Json -Depth 6
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/new-user?top_k=5" | ConvertTo-Json -Depth 6
```

OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Automated verification

The API tests use a small fake candidate source. They cover response fields,
default and zero boost, adjusted versus original scores, missing proxy states,
seen-game exclusion at a high boost, unknown-user fallback, invalid parameters
(including NaN/infinity), once-only startup loading, environment configuration,
and unavailable artifacts. Separate artifact tests use hand-set factors, checking
exact score/ranking round trips, fallback order, exclusion, safe array loading,
corrupt bundles, and startup with fitting forbidden. An export test asserts the
original split seeds and hyperparameters, exactly one fit on training only, and
no access to the reserved partition. All previous tests remain in the suite.

Measured test result: **89 passed** (60 existing cases plus 29 new cases).
The installed Starlette test client emitted one third-party deprecation warning
about its HTTPX integration; all HTTP assertions passed. `pip check` reported no
broken requirements. Tested API dependencies were FastAPI 0.162.0, Pydantic 2.14.2,
Uvicorn 0.54.0, Starlette 1.10.0, and HTTPX 0.28.1, on Python 3.14.0.

## Real-bundle verification

Exported `data/processed/experiment-006/` from the existing local inputs:

- 116,891 training interactions, 12,393 training users, 5,109 training games.
- Steam 200K SHA-256:
  `2464a568e9b6b007d13d34e2e3a6c8de00e5e7443f4913155f365aaa328c2874`.
- Proxy CSV SHA-256:
  `a43adbbc85d5046b1d2911cf2ae8645914fd68714ada0c31bcb66a66b5b66316`.

The export performed one fit and checked a known-user and unknown-user baseline
ranking after restoring the bundle. Further smoke checks replaced ALS `fit` with
a function that raises, then loaded this bundle into FastAPI's test client.
Health, known-user zero/default-boost requests, and unknown-user fallback returned
200; an invalid `top_k=0` returned 422. The unknown user's effective boost was zero.
These checks exercised the ASGI app through TestClient; no persistent server was
left running.

Finally, reconstruct the unchanged validation partition, verify its training
histories equal the bundle histories, and evaluate the **loaded** source through
the existing proxy evaluator. There is no additional fit in this check. Results
on all 5,217 validation users reproduce Experiment 005:

| Boost | Hits | Recall@10 | Indie-tagged exposure@10 | Unknown-metadata exposure@10 |
|---|---:|---:|---:|---:|
| 0 | 2,113 | 0.405022 | 15.55% | 56.58% |
| 0.025 | 2,110 | 0.404447 | 22.59% | 51.86% |

Full-precision values are saved locally in
`data/processed/experiment-006/inference-validation.csv`. This is a serialization
and inference regression check, not new tuning or a test-set estimate. The
reserved test partition is never inspected or evaluated. Prior experiment files
and measured results are preserved.

The default boost remains provisional. This development backend serves existing
user IDs and a popularity fallback; importing arbitrary new user histories,
authentication, production performance tuning, and deployment are outside this
experiment. The exported model intentionally uses training-only history for
validation comparability, rather than refitting on all observed interactions.
