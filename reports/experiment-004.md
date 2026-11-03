# Experiment 004 — Separate indie reranking from recommendation models

Date: 03/11/2026

## Implementation

Models expose `Candidate(game_id, relevance_score)` through a shared candidate
source interface. ALS and popularity implement it; their existing recommendation
methods still return game IDs. Item-similarity recommendations remain unchanged.
The model-independent service filters seen games, applies the separate indie
policy, and then takes the top K. Candidate relevance scores are never modified.
Future two-tower candidate generation can implement the same interface. FastAPI
is not introduced in this experiment; future endpoints should call this service.

The ranking policy adds a configurable nonnegative boost only for explicit indie
labels. AAA and unknown receive no bonus. Missing metadata stays unknown. Equal
adjusted scores retain source order, and zero boost preserves the source ranking.
Unknown users retain their original fallback ordering without boosting.

## Evaluation protocol

- Retain the existing test reservation with seed 42 and validation split with seed 43.
- Fit ALS once on training only: factors 64, alpha 10, regularization 0.1,
  iterations 20, random state 42, CPU threads 1.
- Training interactions: 116,891; validation interactions: 5,217.
- Training catalog: 5,109 games. Rank the full eligible catalog, without sampled negatives.
- Exclude training history only; hidden validation interactions remain eligible.
- Use the same fitted model for baseline and reranked recommendations.
- Do not inspect reserved test contents, score the test partition, or use it for tuning.

No curated metadata was available. As requested, all absent labels were treated
as unknown, and no labels were inferred. Known-label coverage is 0/5,109 training
games. Boost 0.1 is an integration check, not a tuned or recommended value.

Command:

```powershell
.\.venv\Scripts\python.exe -u -m indielens.cli --top-k 10 --indie-boost 0.1
```

## Measured validation results

| Recommendation method | Recall@10 | Indie exposure@10 | AAA share@10 | Unknown share@10 |
|---|---:|---:|---:|---:|
| ALS baseline, boost 0 | 0.4050 | 0.0000 | 0.0000 | 1.0000 |
| ALS with separate reranking, boost 0.1 | 0.4050 | 0.0000 | 0.0000 | 1.0000 |

Reference methods reproduced by the same CLI run: popularity Recall@10 0.2105;
item similarity Recall@10 0.3862. Values are recorded at CLI display precision.

Exposure is the fraction of returned recommendation slots assigned each label,
over unique validation users. Unknown slots remain in the denominator. The zero
indie and AAA shares describe confirmed labels only: they do not establish that
the catalog lacks indie or AAA games. Meaningful indie-promotion tradeoffs require
reviewed metadata. With every label unknown, a positive boost has no effect.

## Verification and limitations

`python -m pytest -q`: 29 tests passed. Tests cover fixed-score ranking, missing
and invalid metadata, conflicting labels, zero boost, negative relevance scores,
seen-game exclusion, unknown-user fallback, short recommendation lists, exposure,
and zero-boost compatibility with ALS and popularity. A CLI regression test checks
split seeds and that all metric calls receive the validation partition; its reserved
test sentinel permits counting but rejects access to contents.

ALS fitting and split logic were not changed. No ALS or boost tuning was performed.
The raw loader and CLI input are still Steam-200K-specific. Other interaction
schemas need a loader producing user_id/game pairs. Titles remain game identifiers
to preserve current experiments; cross-source ingestion will need stable IDs and
an explicit catalog mapping. Metadata alone does not add games to ALS's catalog.
Full-catalog candidate objects favor a clear interface over serving-scale optimization.
