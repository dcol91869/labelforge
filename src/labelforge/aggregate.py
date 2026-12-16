"""Turn multiple noisy annotations into one training label per item.

- majority_vote       per item, ties broken by annotator gold accuracy, then left unresolved
- dawid_skene         EM estimate of each annotator's confusion matrix and item posteriors
- multilabel_vote     per-label majority
- span_consensus      spans chosen by at least `min_votes` annotators (exact match)
- bbox_consensus      IoU clustering + coordinate averaging (weighted box fusion, simplified)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable

import numpy as np

from .agreement import iou


def majority_vote(per_item: dict[Hashable, dict[str, str]],
                  annotator_weight: dict[str, float] | None = None) -> dict[Hashable, dict]:
    out: dict[Hashable, dict] = {}
    for item, votes in per_item.items():
        weights: dict[str, float] = defaultdict(float)
        for ann, lbl in votes.items():
            weights[lbl] += (annotator_weight or {}).get(ann, 1.0)
        ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
        top, score = ranked[0]
        tie = len(ranked) > 1 and abs(ranked[1][1] - score) < 1e-9
        out[item] = {"label": None if tie else top, "confidence": score / sum(weights.values()),
                     "votes": dict(Counter(votes.values())), "resolved": not tie}
    return out


def dawid_skene(per_item: dict[Hashable, dict[str, str]], labels: list[str],
                max_iter: int = 100, tol: float = 1e-6, smoothing: float = 0.01) -> dict[str, object]:
    """Dawid & Skene (1979) EM. Returns item posteriors, MAP labels, annotator confusions and class priors."""
    items = list(per_item)
    annotators = sorted({a for v in per_item.values() for a in v})
    K, I, J = len(labels), len(items), len(annotators)
    li = {l: k for k, l in enumerate(labels)}
    ai = {a: j for j, a in enumerate(annotators)}

    # counts[i, j, k] = 1 if annotator j gave item i label k
    counts = np.zeros((I, J, K))
    for i, it in enumerate(items):
        for a, l in per_item[it].items():
            counts[i, ai[a], li[l]] = 1

    # init T with majority vote proportions
    T = counts.sum(axis=1) + smoothing
    T /= T.sum(axis=1, keepdims=True)

    prev_ll = -np.inf
    for _ in range(max_iter):
        # M-step
        prior = T.mean(axis=0)
        conf = np.einsum("ik,ijl->jkl", T, counts) + smoothing  # [J, true K, observed K]
        conf /= conf.sum(axis=2, keepdims=True)
        # E-step (log space)
        log_t = np.log(prior)[None, :] + np.einsum("ijl,jkl->ik", counts, np.log(conf))
        m = log_t.max(axis=1, keepdims=True)
        T = np.exp(log_t - m)
        z = T.sum(axis=1, keepdims=True)
        T /= z
        ll = float((np.log(z) + m).sum())
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return {
        "posteriors": {it: dict(zip(labels, T[i].round(6).tolist())) for i, it in enumerate(items)},
        "labels": {it: labels[int(T[i].argmax())] for i, it in enumerate(items)},
        "confidence": {it: float(T[i].max()) for i, it in enumerate(items)},
        "annotator_accuracy": {a: float((np.diag(conf[ai[a]]) * prior).sum()) for a in annotators},
        "confusion": {a: conf[ai[a]].round(4).tolist() for a in annotators},
        "class_prior": dict(zip(labels, prior.round(6).tolist())),
    }


def multilabel_vote(per_item: dict[Hashable, dict[str, list[str]]], threshold: float = 0.5) -> dict[Hashable, dict]:
    out = {}
    for item, anns in per_item.items():
        n = len(anns)
        c = Counter(l for labels in anns.values() for l in labels)
        out[item] = {"labels": sorted(l for l, k in c.items() if k / n >= threshold),
                     "label_share": {l: k / n for l, k in c.items()}}
    return out


def span_consensus(per_item: dict[Hashable, dict[str, list[dict]]], min_votes: int | None = None) -> dict[Hashable, dict]:
    out = {}
    for item, anns in per_item.items():
        need = min_votes or (len(anns) // 2 + 1)
        c = Counter((s["start"], s["end"], s["label"]) for spans in anns.values() for s in spans)
        chosen = sorted((k for k, v in c.items() if v >= need), key=lambda t: (t[0], t[1]))
        kept, last_end = [], -1
        for s, e, l in chosen:  # drop overlaps, keeping the earlier span
            if s >= last_end:
                kept.append({"start": s, "end": e, "label": l})
                last_end = e
        out[item] = {"spans": kept, "disputed": [list(k) for k, v in c.items() if v < need]}
    return out


def bbox_consensus(per_item: dict[Hashable, dict[str, list[dict]]], iou_thr: float = 0.5,
                   min_votes: int | None = None) -> dict[Hashable, dict]:
    out = {}
    for item, anns in per_item.items():
        need = min_votes or (len(anns) // 2 + 1)
        clusters: list[dict] = []  # {"label", "boxes": [(annotator, box)]}
        for ann, boxes in anns.items():
            for b in boxes:
                best, best_iou = None, iou_thr
                for cl in clusters:
                    if cl["label"] != b["label"] or any(a == ann for a, _ in cl["boxes"]):
                        continue
                    mean = _mean_box([bx for _, bx in cl["boxes"]], cl["label"])
                    s = iou(mean, b)
                    if s >= best_iou:
                        best, best_iou = cl, s
                if best is None:
                    clusters.append({"label": b["label"], "boxes": [(ann, b)]})
                else:
                    best["boxes"].append((ann, b))
        fused = [{**_mean_box([b for _, b in cl["boxes"]], cl["label"]), "votes": len(cl["boxes"])}
                 for cl in clusters if len(cl["boxes"]) >= need]
        out[item] = {"boxes": fused, "dropped_clusters": sum(len(cl["boxes"]) < need for cl in clusters)}
    return out


def _mean_box(boxes: list[dict], label: str) -> dict:
    return {k: round(float(np.mean([b[k] for b in boxes])), 2) for k in ("x", "y", "w", "h")} | {"label": label}
