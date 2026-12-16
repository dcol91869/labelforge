# LabelForge

![LabelForge: quality-first data annotation for machine learning](docs/assets/labelforge-banner.png)

**Quality-first data annotation for machine learning.**

Most labelling tools are good at drawing boxes and bad at the hard part: knowing whether
your labels can be trusted. LabelForge is a small, dependency-light annotation backend built
around label quality: overlap routing, hidden gold checks, inter-annotator agreement,
statistically principled annotator pausing, Dawid–Skene consensus and active learning, with
exports straight into training formats.

[![CI](https://github.com/dcol91869/labelforge/actions/workflows/ci.yml/badge.svg)](../../actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![licence](https://img.shields.io/badge/licence-Apache--2.0-green)

## Features

| Area | What you get |
|---|---|
| **Task types** | Text classification, multi-label, NER spans, bounding boxes, each with strict payload validation (labels, span bounds/overlaps, boxes within image) |
| **Routing** | Priority queue with configurable overlap (N annotators per item), leases with expiry, no double-labelling, idempotent `next` |
| **Gold checks** | Gold items interleaved at a configurable rate; the gold answer and the "is gold" flag are never sent to the annotator |
| **Annotator QA** | Gold accuracy, agreement with consensus, speed-outlier (click-through) flags; automatic pause when the **95% Wilson upper bound** of accuracy falls below threshold, so annotators aren't paused on a few unlucky checks |
| **Agreement** | Cohen's κ, Fleiss' κ, Krippendorff's α (missing data OK), span F1 for NER, IoU/F1 for boxes |
| **Consensus** | Majority vote (gold-accuracy weighted, ties left unresolved), **Dawid–Skene EM** with per-annotator confusion matrices, multi-label vote, span vote, box fusion |
| **Active learning** | Upload model scores; reprioritise by entropy, margin or least-confidence, plus a disagreement boost |
| **Pre-annotation** | Model predictions shown to annotators as suggestions (never on gold items) |
| **Export** | JSONL (all types, optional raw annotations and confidence filter), CoNLL BIO (NER), COCO (detection) |
| **Interfaces** | REST API (FastAPI, token auth, annotator identity bound to the token) and CLI |
| **Storage** | SQLite (WAL) by default; small `Store` interface for a Postgres backend |

## Why Dawid–Skene matters

Majority vote treats every annotator as equally reliable. Dawid–Skene learns each annotator's
confusion matrix and weights them accordingly. From `benchmarks/aggregation_benchmark.py`
(3 classes, 3 annotators per item, 300 items, mean of 20 seeds):

| Scenario | Majority vote | Dawid–Skene |
|---|---:|---:|
| All competent (75–95% accurate) | 0.926 | **0.942** |
| Two random spammers in a pool of five | 0.731 | **0.877** |
| One adversarial annotator (5% accurate) | 0.784 | **0.914** |

## Quick start

```bash
pip install -e ".[server,dev]"

# Simulated run: six annotators (one spammer) label 200 reviews; prints progress, agreement,
# consensus accuracy against ground truth and per-annotator QA.
labelforge demo

# Real project
labelforge init   --db lf.db --config examples/sentiment_project.json
labelforge import --db lf.db --project 1 --items examples/sentiment_items.jsonl
LABELFORGE_TOKENS="alice:tok-a,bob:tok-b" LABELFORGE_ADMIN_TOKEN=change-me labelforge serve --db lf.db
labelforge stats  --db lf.db --project 1
labelforge export --db lf.db --project 1 --format jsonl --min-confidence 0.8 > train.jsonl
```

## REST API

| Method | Path | Who | Purpose |
|---|---|---|---|
| `POST` | `/projects` | admin | Create a project (`ProjectConfig`) |
| `POST` | `/projects/{id}/items` | admin | Bulk import items (optionally with `gold`) |
| `POST` | `/projects/{id}/predictions` | admin | Upload model pre-annotations and class scores |
| `POST` | `/projects/{id}/reprioritise?strategy=entropy` | admin | Active-learning reprioritisation |
| `GET` | `/projects/{id}/stats` | admin | Progress, agreement, annotator QA |
| `GET` | `/projects/{id}/export?fmt=jsonl\|conll\|coco` | admin | Training export |
| `GET` | `/projects/{id}/next` | annotator | Lease the next task (with any prediction) |
| `POST` | `/items/{id}/annotations` | annotator | Submit `{payload, seconds_spent}` |
| `POST` | `/items/{id}/skip` | annotator | Release a lease |

Interactive docs at `/docs` when the server is running.

### Payload formats

```jsonc
// classification
{"label": "positive"}
// multilabel
{"labels": ["toxic", "insult"]}
// ner (character offsets, end exclusive, no overlaps)
{"spans": [{"start": 26, "end": 38, "label": "DATE"}]}
// bbox (pixels, top-left origin)
{"boxes": [{"x": 10, "y": 20, "w": 50, "h": 40, "label": "car"}]}
```

## Project configuration

```json
{
  "name": "Product review sentiment",
  "task_type": "classification",
  "labels": ["negative", "neutral", "positive"],
  "instructions": "Label the overall sentiment...",
  "overlap": 3,
  "gold_rate": 0.1,
  "lease_minutes": 30,
  "min_annotator_accuracy": 0.7
}
```

## Layout

```
src/labelforge/
  models.py       task types, project config, payload validation
  store.py        SQLite persistence (projects, items, annotations, leases, predictions)
  queue.py        routing: leases, overlap, gold interleaving, Wilson-bound pausing
  agreement.py    Cohen, Fleiss, Krippendorff, span F1, IoU / box F1
  aggregate.py    majority vote, Dawid–Skene, multilabel, span and box consensus
  consensus.py    project-level agreement, consensus and progress
  quality.py      gold accuracy, consensus agreement, speed flags
  active.py       uncertainty sampling and disagreement boost
  export/         JSONL, CoNLL, COCO
  api/            FastAPI app
  cli.py          command line
benchmarks/       aggregation benchmark
docs/             architecture and roadmap
tests/            34 tests: validation, routing, metrics (checked against published worked examples), API
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests benchmarks
python benchmarks/aggregation_benchmark.py
```

## Roadmap

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#roadmap). Highlights: web annotation UI,
Postgres backend, OIDC auth, Label Studio / CVAT import, relation and segmentation tasks,
annotator-skill-aware routing using Dawid–Skene confusion matrices.

## Licence

Apache-2.0
