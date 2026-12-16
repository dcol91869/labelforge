# LabelForge architecture

## Design goals

1. **Trustworthy labels over fast labels.** Every design decision favours measurable label quality:
   overlap, hidden gold, agreement metrics and probabilistic aggregation are core, not add-ons.
2. **Small and auditable.** Pure Python, two runtime dependencies (pydantic, numpy), SQLite by
   default. Every metric has a test against a known value.
3. **Backend-first.** A clean REST API lets teams bring their own UI, or embed annotation into
   existing tools; a reference UI is on the roadmap.

## Data model

```
Project ──< Item ──< Annotation (one per annotator per item)
             │
             ├── Lease (annotator, expires_at): soft lock while someone is working
             ├── Prediction (model, payload, class scores): pre-annotation + active learning
             └── gold (optional known-correct payload)
```

- Items carry `priority`; the queue serves highest priority first.
- `UNIQUE(item_id, annotator)` makes double-labelling impossible at the storage layer.
- Payloads are validated against the project's task type and label set before storage. Gold
  payloads are validated at import, so a typo in gold can't silently mark everyone wrong.

## Routing algorithm (`queue.next_task`)

```
purge expired leases
if annotator already holds a live lease → return it (idempotent; refresh expiry)
if annotator's gold-accuracy upper bound < threshold → raise AnnotatorPaused
roll = hash(annotator, n_done) ∈ [0,1)      # deterministic, reproducible
if roll < gold_rate → try an unseen gold item
otherwise / fallback → highest-priority item where
      annotations + other annotators' live leases < overlap
      and this annotator hasn't annotated it
lease it for lease_minutes
```

Gold items are interleaved with real work rather than served in a block, and are never served once
real work runs out (so annotators can't infer that the remaining items are checks).

### Why a Wilson bound for pausing

A raw accuracy threshold after *n* checks pauses good annotators on bad luck: an 85%-accurate
annotator scores ≤ 60% on 5 checks about 16% of the time. LabelForge pauses only when the one-sided
95% Wilson upper bound is below the threshold, meaning we're confident they're under it. Spammers
are still caught quickly because their bound collapses as checks accumulate.

## Aggregation

| Task | Method | Notes |
|---|---|---|
| Classification, ≥3 distinct annotators | Dawid–Skene EM | Learns per-annotator confusion matrices; returns posteriors, so exports can filter on confidence |
| Classification, fewer annotators | Weighted majority vote | Weights = gold accuracy where known; ties left **unresolved** rather than guessed |
| Multi-label | Per-label majority | Returns per-label share |
| NER | Exact-span vote | Overlap-free result; disputed spans reported for adjudication |
| Bounding boxes | IoU clustering + coordinate mean | Same-label, one box per annotator per cluster, ≥ majority votes |

## Security model

- Annotator identity comes from the bearer token, never the request body.
- Gold answers and the `is_gold` flag are stripped from every annotator-facing response.
- Predictions are not shown on gold items (prevents leakage when gold was model-assisted).
- Admin endpoints require a separate admin token. Use OIDC / SSO in production (roadmap).

## Scaling notes

SQLite in WAL mode handles a single team with millions of items. `candidate_rows` uses indexed
lookups on `(project_id, priority)` and per-item annotation counts; for very large concurrent pools,
move to the Postgres backend and use `SELECT … FOR UPDATE SKIP LOCKED` for leases.

## Roadmap

| Milestone | Scope |
|---|---|
| 0.2 | Reference web UI (React) for text classification and NER; keyboard-first |
| 0.3 | Postgres store, `SKIP LOCKED` leasing, Alembic migrations |
| 0.4 | OIDC auth, roles (admin / reviewer / annotator), audit log of adjudications |
| 0.5 | Adjudication queue for unresolved / disputed items |
| 0.6 | Skill-aware routing: send items to annotators whose DS confusion matrix is strongest for the predicted class |
| 0.7 | Import/export adapters: Label Studio, CVAT, Hugging Face `datasets` |
| 0.8 | Relation extraction, polygon / mask segmentation, audio spans |
| 1.0 | Stable API, plugin system for task types and aggregators |
