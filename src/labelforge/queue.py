"""Task routing: who labels what next.

Rules, in order:
1. An annotator with an unexpired lease gets that item back (idempotent refresh / reconnect).
2. With probability `gold_rate` (deterministic per annotator & count) serve a gold item they haven't seen.
3. Otherwise serve the highest-priority item that still needs labels: fewer than `overlap`
   annotations + other annotators' live leases, and not already done by this annotator.
4. Annotators are paused when we are ~95% confident their gold accuracy is below
   `min_annotator_accuracy`: the upper Wilson score bound of their accuracy falls under the threshold.
   This avoids pausing good annotators on a few unlucky checks while still catching spammers quickly.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .models import Item
from .quality import annotator_gold_accuracy
from .store import Store

MIN_GOLD_FOR_PAUSE = 5


def wilson_upper(p: float, n: int, z: float = 1.645) -> float:
    """One-sided 95% upper Wilson score bound for a binomial proportion."""
    if n == 0:
        return 1.0
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + margin) / denom


@dataclass
class Assignment:
    item: Item
    is_gold: bool
    lease_expires_at: datetime | None
    prediction: dict[str, Any] | None


class AnnotatorPaused(RuntimeError):
    pass


def _gold_roll(annotator: str, n: int) -> float:
    h = hashlib.sha256(f"{annotator}:{n}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def next_task(store: Store, project_id: int, annotator: str) -> Assignment | None:
    project = store.get_project(project_id)
    store.purge_expired_leases()

    leased = store.existing_lease(project_id, annotator)
    if leased is not None:
        item = store.row_to_item(leased)
        exp = store.lease(item.id, annotator, project.lease_minutes)
        return Assignment(item=_strip_gold(item), is_gold=item.gold is not None, lease_expires_at=exp,
                          prediction=None if item.gold else store.get_prediction(item.id))

    acc = annotator_gold_accuracy(store, project_id).get(annotator)
    if (acc and acc["n"] >= MIN_GOLD_FOR_PAUSE
            and wilson_upper(acc["accuracy"], acc["n"]) < project.min_annotator_accuracy):
        raise AnnotatorPaused(
            f"{annotator} paused: gold accuracy {acc['accuracy']:.0%} over {acc['n']} checks "
            f"(95% upper bound below {project.min_annotator_accuracy:.0%}); review required"
        )

    n_done = store.count_annotations_by(project_id, annotator)
    want_gold = project.gold_rate > 0 and _gold_roll(annotator, n_done) < project.gold_rate
    # Gold is interleaved with real work, never served on its own once real work is exhausted.
    for gold in ([True, False] if want_gold else [False]):
        rows = store.candidate_rows(project_id, annotator, project.overlap, gold=gold, limit=1)
        if rows:
            item = store.row_to_item(rows[0])
            exp = store.lease(item.id, annotator, project.lease_minutes)
            # Gold items never show predictions (would leak the answer if the model is the gold source)
            return Assignment(item=_strip_gold(item), is_gold=gold, lease_expires_at=exp,
                              prediction=None if gold else store.get_prediction(item.id))
    return None


def _strip_gold(item: Item) -> Item:
    """Never send the gold answer to the client."""
    return item.model_copy(update={"gold": None})
