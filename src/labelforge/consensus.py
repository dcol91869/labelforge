"""Project-level glue: group annotations, compute agreement and consensus labels per task type."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from . import aggregate, agreement
from .models import TaskType
from .quality import annotator_gold_accuracy
from .store import Store


def grouped(store: Store, project_id: int, include_gold: bool = False) -> dict[int, dict[str, dict[str, Any]]]:
    gold_ids = {it.id for it in store.list_items(project_id) if it.gold is not None}
    out: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for a in store.annotations_for_project(project_id):
        if include_gold or a.item_id not in gold_ids:
            out[a.item_id][a.annotator] = a.payload
    return dict(out)


def project_agreement(store: Store, project_id: int) -> dict[str, Any]:
    project = store.get_project(project_id)
    g = {k: v for k, v in grouped(store, project_id).items() if len(v) >= 2}
    if not g:
        return {"items_with_overlap": 0}
    res: dict[str, Any] = {"items_with_overlap": len(g)}
    tt = project.task_type
    if tt is TaskType.CLASSIFICATION:
        units = {i: {a: p["label"] for a, p in anns.items()} for i, anns in g.items()}
        alpha = agreement.krippendorff_alpha(units)
        res.update(krippendorff_alpha=alpha, interpretation=agreement.interpret_kappa(alpha))
        sizes = {len(v) for v in units.values()}
        if len(sizes) == 1:
            res["fleiss_kappa"] = agreement.fleiss_kappa([list(v.values()) for v in units.values()])
    elif tt is TaskType.MULTILABEL:
        per_label = {}
        for lbl in project.labels:
            units = {i: {a: lbl in p["labels"] for a, p in anns.items()} for i, anns in g.items()}
            try:
                per_label[lbl] = agreement.krippendorff_alpha(units)
            except ValueError:
                pass
        res["per_label_alpha"] = per_label
    elif tt is TaskType.NER:
        res["span_f1"] = agreement.span_f1(g)
    elif tt is TaskType.BBOX:
        res.update(agreement.bbox_agreement(g))
    return res


def project_consensus(store: Store, project_id: int, method: str = "auto") -> dict[int, dict[str, Any]]:
    """Return {item_id: consensus_payload (+ metadata)} for non-gold items with at least one annotation."""
    project = store.get_project(project_id)
    g = grouped(store, project_id)
    if not g:
        return {}
    tt = project.task_type
    if tt is TaskType.CLASSIFICATION:
        votes = {i: {a: p["label"] for a, p in anns.items()} for i, anns in g.items()}
        if method in ("auto", "dawid_skene") and len({a for v in votes.values() for a in v}) >= 3:
            ds = aggregate.dawid_skene(votes, project.labels)
            return {i: {"label": ds["labels"][i], "confidence": ds["confidence"][i], "method": "dawid_skene"}
                    for i in votes}
        weights = {a: v["accuracy"] for a, v in annotator_gold_accuracy(store, project_id).items()}
        mv = aggregate.majority_vote(votes, weights or None)
        return {i: {"label": r["label"], "confidence": r["confidence"], "method": "majority_vote"}
                for i, r in mv.items() if r["resolved"]}
    if tt is TaskType.MULTILABEL:
        return {i: {**r, "method": "multilabel_vote"}
                for i, r in aggregate.multilabel_vote({i: {a: p["labels"] for a, p in anns.items()} for i, anns in g.items()}).items()}
    if tt is TaskType.NER:
        return {i: {**r, "method": "span_vote"}
                for i, r in aggregate.span_consensus({i: {a: p["spans"] for a, p in anns.items()} for i, anns in g.items()}).items()}
    if tt is TaskType.BBOX:
        return {i: {**r, "method": "box_fusion"}
                for i, r in aggregate.bbox_consensus({i: {a: p["boxes"] for a, p in anns.items()} for i, anns in g.items()}).items()}
    raise ValueError(tt)


def progress(store: Store, project_id: int) -> dict[str, Any]:
    project = store.get_project(project_id)
    items = [i for i in store.list_items(project_id) if i.gold is None]
    g = grouped(store, project_id)
    done = sum(1 for i in items if len(g.get(i.id, {})) >= project.overlap)
    started = sum(1 for i in items if g.get(i.id))
    return {"items": len(items), "complete": done, "in_progress": started - done,
            "not_started": len(items) - started,
            "percent_complete": round(100 * done / len(items), 1) if items else 0.0}
