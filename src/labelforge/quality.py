"""Annotator quality: gold accuracy, agreement with consensus, speed outliers."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .agreement import _span_set, match_boxes
from .models import TaskType


def payload_score(task_type: TaskType, got: dict[str, Any], want: dict[str, Any]) -> float:
    """Similarity in [0, 1] between an annotation and a reference payload."""
    if task_type is TaskType.CLASSIFICATION:
        return float(got.get("label") == want.get("label"))
    if task_type is TaskType.MULTILABEL:
        a, b = set(got.get("labels", [])), set(want.get("labels", []))
        return 1.0 if not a and not b else len(a & b) / len(a | b)  # Jaccard
    if task_type is TaskType.NER:
        a, b = _span_set(got), _span_set(want)
        d = len(a) + len(b)
        return 1.0 if d == 0 else 2 * len(a & b) / d
    if task_type is TaskType.BBOX:
        ga, wb = got.get("boxes", []), want.get("boxes", [])
        d = len(ga) + len(wb)
        return 1.0 if d == 0 else 2 * len(match_boxes(ga, wb, 0.5)) / d
    raise ValueError(task_type)


def annotator_gold_accuracy(store, project_id: int) -> dict[str, dict[str, float]]:
    project = store.get_project(project_id)
    gold = {it.id: it.gold for it in store.list_items(project_id) if it.gold is not None}
    scores: dict[str, list[float]] = defaultdict(list)
    for ann in store.annotations_for_project(project_id):
        if ann.item_id in gold:
            scores[ann.annotator].append(payload_score(project.task_type, ann.payload, gold[ann.item_id]))
    return {a: {"accuracy": sum(s) / len(s), "n": len(s)} for a, s in scores.items()}


def annotator_report(store, project_id: int, consensus: dict[int, dict[str, Any]] | None = None) -> dict[str, dict]:
    """Per-annotator: volume, gold accuracy, agreement with consensus, median seconds, speed flag."""
    project = store.get_project(project_id)
    anns = store.annotations_for_project(project_id)
    gold = annotator_gold_accuracy(store, project_id)
    by_ann: dict[str, list] = defaultdict(list)
    for a in anns:
        by_ann[a.annotator].append(a)

    all_times = [a.seconds_spent for a in anns if a.seconds_spent]
    global_median = median(all_times) if all_times else None

    report = {}
    for name, lst in by_ann.items():
        times = [a.seconds_spent for a in lst if a.seconds_spent]
        med = median(times) if times else None
        agree = None
        if consensus:
            s = [payload_score(project.task_type, a.payload, consensus[a.item_id])
                 for a in lst if consensus.get(a.item_id)]
            agree = sum(s) / len(s) if s else None
        report[name] = {
            "annotations": len(lst),
            "gold_accuracy": gold.get(name, {}).get("accuracy"),
            "gold_checks": gold.get(name, {}).get("n", 0),
            "consensus_agreement": agree,
            "median_seconds": med,
            # Much faster than peers is a common sign of click-through spam
            "speed_flag": bool(med and global_median and med < 0.25 * global_median),
        }
    return report
