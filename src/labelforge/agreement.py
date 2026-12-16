"""Inter-annotator agreement metrics.

- cohen_kappa        two annotators, nominal labels
- fleiss_kappa       fixed number of raters per item
- krippendorff_alpha any number of raters, missing data allowed (nominal metric)
- span_f1            exact-match span agreement for NER (pairwise, micro-averaged)
- bbox_agreement     mean best-match IoU and label-matched F1 at an IoU threshold
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from itertools import combinations

import numpy as np


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label sequences")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Sequence[Sequence[Hashable]]) -> float:
    """`ratings[i]` is the list of labels given to item i; every item must have the same rater count."""
    if not ratings:
        raise ValueError("no items")
    m = len(ratings[0])
    if m < 2 or any(len(r) != m for r in ratings):
        raise ValueError("fleiss_kappa needs the same number (>=2) of ratings per item")
    cats = sorted({c for r in ratings for c in r}, key=str)
    idx = {c: i for i, c in enumerate(cats)}
    counts = np.zeros((len(ratings), len(cats)))
    for i, r in enumerate(ratings):
        for c in r:
            counts[i, idx[c]] += 1
    p_i = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_bar = p_i.mean()
    p_j = counts.sum(axis=0) / (len(ratings) * m)
    pe = float((p_j ** 2).sum())
    return 1.0 if pe == 1 else float((p_bar - pe) / (1 - pe))


def krippendorff_alpha(units: dict[Hashable, dict[str, Hashable]]) -> float:
    """Nominal Krippendorff's alpha. `units[item][annotator] = label`; units with <2 ratings are ignored."""
    coincidence: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    for ratings in units.values():
        vals = list(ratings.values())
        m = len(vals)
        if m < 2:
            continue
        for i, j in ((i, j) for i in range(m) for j in range(m) if i != j):
            coincidence[(vals[i], vals[j])] += 1 / (m - 1)
    if not coincidence:
        raise ValueError("no unit has two or more ratings")
    n_c: dict[Hashable, float] = defaultdict(float)
    for (c, _), v in coincidence.items():
        n_c[c] += v
    n = sum(n_c.values())
    d_o = sum(v for (c, k), v in coincidence.items() if c != k) / n
    d_e = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def _span_set(payload: dict) -> set[tuple[int, int, str]]:
    return {(s["start"], s["end"], s["label"]) for s in payload.get("spans", [])}


def span_f1(per_item: dict[Hashable, dict[str, dict]]) -> float:
    """Pairwise exact-match F1 between annotators' span sets, micro-averaged over items and pairs."""
    tp = fp = fn = 0
    for anns in per_item.values():
        for a, b in combinations(anns.values(), 2):
            sa, sb = _span_set(a), _span_set(b)
            tp += len(sa & sb)
            fp += len(sa - sb)
            fn += len(sb - sa)
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else 2 * tp / denom


def iou(a: dict, b: dict) -> float:
    ax2, ay2, bx2, by2 = a["x"] + a["w"], a["y"] + a["h"], b["x"] + b["w"], b["y"] + b["h"]
    iw = max(0.0, min(ax2, bx2) - max(a["x"], b["x"]))
    ih = max(0.0, min(ay2, by2) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def match_boxes(a: list[dict], b: list[dict], thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching of same-label boxes by IoU (highest first)."""
    pairs = sorted(
        ((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x["label"] == y["label"]),
        reverse=True,
    )
    used_a, used_b, out = set(), set(), []
    for score, i, j in pairs:
        if score < thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j, score))
    return out


def bbox_agreement(per_item: dict[Hashable, dict[str, dict]], thr: float = 0.5) -> dict[str, float]:
    tp = fp = fn = 0
    ious: list[float] = []
    for anns in per_item.values():
        for a, b in combinations(anns.values(), 2):
            ba, bb = a.get("boxes", []), b.get("boxes", [])
            m = match_boxes(ba, bb, thr)
            tp += len(m)
            fp += len(ba) - len(m)
            fn += len(bb) - len(m)
            ious.extend(s for *_, s in m)
    denom = 2 * tp + fp + fn
    return {"f1": 1.0 if denom == 0 else 2 * tp / denom, "mean_iou": float(np.mean(ious)) if ious else 0.0}


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    for limit, label in [(0.0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= limit:
            return label
    return "almost perfect"
