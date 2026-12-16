"""Command-line interface.

    labelforge init   --db lf.db --config examples/sentiment_project.json
    labelforge import --db lf.db --project 1 --items examples/sentiment_items.jsonl
    labelforge stats  --db lf.db --project 1
    labelforge export --db lf.db --project 1 --format jsonl > labels.jsonl
    labelforge serve  --db lf.db --port 8000
    labelforge demo                       # simulated annotators end to end, in memory
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .consensus import progress, project_agreement, project_consensus
from .export import to_coco, to_conll, to_jsonl
from .models import ItemIn, ProjectConfig
from .quality import annotator_report
from .queue import AnnotatorPaused, next_task
from .store import Store


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_init(a) -> int:
    cfg = ProjectConfig.model_validate_json(Path(a.config).read_text())
    p = Store(a.db).create_project(cfg)
    print(f"created project {p.id}: {p.name} ({p.task_type.value}, labels={p.labels})")
    return 0


def cmd_import(a) -> int:
    lines = Path(a.items).read_text(encoding="utf-8").splitlines()
    items = [ItemIn.model_validate_json(l) for l in lines if l.strip()]
    ids = Store(a.db).add_items(a.project, items)
    print(f"imported {len(ids)} items into project {a.project}")
    return 0


def cmd_stats(a) -> int:
    s = Store(a.db)
    cons = project_consensus(s, a.project)
    _print({"progress": progress(s, a.project), "agreement": project_agreement(s, a.project),
            "annotators": annotator_report(s, a.project, cons)})
    return 0


def cmd_export(a) -> int:
    s = Store(a.db)
    if a.format == "coco":
        _print(to_coco(s, a.project))
    elif a.format == "conll":
        sys.stdout.write("\n".join(to_conll(s, a.project)))
    else:
        for line in to_jsonl(s, a.project, a.include_raw, a.min_confidence):
            print(line)
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(Store(a.db)), host=a.host, port=a.port)
    return 0


def cmd_demo(a) -> int:
    """Six simulated annotators of varying quality label a synthetic sentiment set."""
    rng = random.Random(a.seed)
    s = Store()
    p = s.create_project(ProjectConfig(name="demo-sentiment", task_type="classification",
                                       labels=["negative", "neutral", "positive"], overlap=3, gold_rate=0.15))
    words = {"negative": "terrible awful broken refund", "neutral": "okay arrived average fine",
             "positive": "excellent love great perfect"}
    items, labels = [], []
    for i in range(a.items):
        lbl = rng.choice(p.labels)
        labels.append(lbl)
        items.append(ItemIn(external_id=f"r{i}", text=f"review {i}: " + " ".join(rng.sample(words[lbl].split(), 2)),
                            gold={"label": lbl} if i < a.items // 10 else None))
    truth = dict(zip(s.add_items(p.id, items), labels))
    skill = {"ann_expert": 0.95, "ann_good": 0.88, "ann_solid": 0.85, "ann_ok": 0.78, "ann_new": 0.7,
             "ann_spam": 0.34}
    paused = set()
    for _ in range(a.items * 4):
        for name, acc in skill.items():
            if name in paused:
                continue
            try:
                task = next_task(s, p.id, name)
            except AnnotatorPaused as e:
                print(f"  ⏸ {e}")
                paused.add(name)
                continue
            if task is None:
                continue
            t = truth[task.item.id]
            lbl = t if rng.random() < acc else rng.choice([l for l in p.labels if l != t])
            s.add_annotation(task.item.id, name, {"label": lbl}, seconds_spent=rng.uniform(1, 3) if name == "ann_spam" else rng.uniform(6, 20))
    cons = project_consensus(s, p.id)
    correct = sum(c["label"] == truth[i] for i, c in cons.items())
    _print({"progress": progress(s, p.id), "agreement": project_agreement(s, p.id),
            "consensus_accuracy_vs_truth": round(correct / len(cons), 3) if cons else None,
            "consensus_method": next(iter(cons.values()))["method"] if cons else None,
            "annotators": annotator_report(s, p.id, cons)})
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="labelforge", description="Quality-first ML data annotation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def db(p):
        p.add_argument("--db", default="labelforge.db")

    p = sub.add_parser("init"); db(p); p.add_argument("--config", required=True); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("import"); db(p); p.add_argument("--project", type=int, required=True)
    p.add_argument("--items", required=True); p.set_defaults(fn=cmd_import)
    p = sub.add_parser("stats"); db(p); p.add_argument("--project", type=int, required=True); p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("export"); db(p); p.add_argument("--project", type=int, required=True)
    p.add_argument("--format", choices=["jsonl", "conll", "coco"], default="jsonl")
    p.add_argument("--include-raw", action="store_true"); p.add_argument("--min-confidence", type=float, default=0.0)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("serve"); db(p); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("demo"); p.add_argument("--items", type=int, default=200)
    p.add_argument("--seed", type=int, default=7); p.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
