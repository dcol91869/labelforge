"""Active learning: rank unlabelled items so annotators see the most informative ones first.

Model predictions are uploaded as per-class probability scores. Strategies:
- least_confidence  1 - max p
- margin            1 - (p1 - p2)
- entropy           normalised Shannon entropy
Plus optional disagreement boost: items where existing annotators disagree get re-prioritised.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from .store import Store


def least_confidence(p: dict[str, float]) -> float:
    return 1 - max(p.values())


def margin(p: dict[str, float]) -> float:
    top = sorted(p.values(), reverse=True) + [0.0]
    return 1 - (top[0] - top[1])


def entropy(p: dict[str, float]) -> float:
    vals = [v for v in p.values() if v > 0]
    if len(p) < 2:
        return 0.0
    return -sum(v * math.log(v) for v in vals) / math.log(len(p))


STRATEGIES: dict[str, Callable[[dict[str, float]], float]] = {
    "least_confidence": least_confidence,
    "margin": margin,
    "entropy": entropy,
}


def _normalise(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(v, 0.0) for v in scores.values())
    if total <= 0:
        raise ValueError("scores must contain a positive value")
    return {k: max(v, 0.0) / total for k, v in scores.items()}


def reprioritise(store: Store, project_id: int, strategy: str = "entropy", disagreement_boost: float = 0.5) -> dict[int, float]:
    """Compute and persist item priorities. Returns {item_id: priority}."""
    fn = STRATEGIES[strategy]
    preds = store.predictions_for_project(project_id)
    anns_by_item: dict[int, list] = {}
    for a in store.annotations_for_project(project_id):
        anns_by_item.setdefault(a.item_id, []).append(a.payload)

    priorities: dict[int, float] = {}
    for item in store.list_items(project_id):
        if item.gold is not None:
            continue
        score = 0.0
        p = preds.get(item.id)
        if p and p.get("scores"):
            score = fn(_normalise(p["scores"]))
        anns = anns_by_item.get(item.id, [])
        if len(anns) >= 2:
            distinct = len({repr(sorted(a.items())) for a in anns})
            if distinct > 1:
                score += disagreement_boost * (distinct - 1) / (len(anns) - 1)
        priorities[item.id] = round(score, 6)
    store.set_priorities(priorities)
    return priorities
