"""Exporters: training-ready files from consensus labels.

- to_jsonl  every task type; one record per item with consensus, raw annotations optional
- to_conll  NER; whitespace tokenisation with BIO tags
- to_coco   bbox; COCO detection JSON
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from ..consensus import grouped, project_consensus
from ..models import TaskType
from ..store import Store


def to_jsonl(store: Store, project_id: int, include_raw: bool = False, min_confidence: float = 0.0) -> Iterator[str]:
    cons = project_consensus(store, project_id)
    raw = grouped(store, project_id) if include_raw else {}
    for item in store.list_items(project_id):
        if item.gold is not None or item.id not in cons:
            continue
        c = cons[item.id]
        if c.get("confidence", 1.0) < min_confidence:
            continue
        rec: dict[str, Any] = {"id": item.external_id or item.id, "text": item.text, "image_url": item.image_url,
                               "meta": item.meta, "label": c}
        if include_raw:
            rec["annotations"] = raw.get(item.id, {})
        yield json.dumps({k: v for k, v in rec.items() if v not in (None, {}, [])}, ensure_ascii=False)


_TOKEN = re.compile(r"\S+")


def to_conll(store: Store, project_id: int) -> Iterator[str]:
    if store.task_type(project_id) is not TaskType.NER:
        raise ValueError("CoNLL export is only for NER projects")
    cons = project_consensus(store, project_id)
    for item in store.list_items(project_id):
        if item.id not in cons or item.gold is not None:
            continue
        spans = cons[item.id]["spans"]
        lines = [f"# id = {item.external_id or item.id}"]
        for m in _TOKEN.finditer(item.text or ""):
            tag = "O"
            for s in spans:
                if m.start() >= s["start"] and m.end() <= s["end"]:
                    tag = ("B-" if m.start() == s["start"] or not _inside_prev(item.text, s, m.start()) else "I-") + s["label"]
                    break
            lines.append(f"{m.group()}\t{tag}")
        yield "\n".join(lines) + "\n"


def _inside_prev(text: str | None, span: dict, tok_start: int) -> bool:
    """True if a previous token in the same span exists (so this token is I-)."""
    return any(not c.isspace() for c in (text or "")[span["start"]:tok_start])


def to_coco(store: Store, project_id: int) -> dict[str, Any]:
    project = store.get_project(project_id)
    if project.task_type is not TaskType.BBOX:
        raise ValueError("COCO export is only for bbox projects")
    cons = project_consensus(store, project_id)
    cats = [{"id": i + 1, "name": l} for i, l in enumerate(project.labels)]
    cat_id = {c["name"]: c["id"] for c in cats}
    images, annotations, ann_id = [], [], 1
    for item in store.list_items(project_id):
        if item.id not in cons or item.gold is not None:
            continue
        images.append({"id": item.id, "file_name": item.image_url, "width": item.image_width, "height": item.image_height})
        for b in cons[item.id]["boxes"]:
            annotations.append({"id": ann_id, "image_id": item.id, "category_id": cat_id[b["label"]],
                                "bbox": [b["x"], b["y"], b["w"], b["h"]], "area": b["w"] * b["h"], "iscrowd": 0})
            ann_id += 1
    return {"info": {"description": project.name}, "images": images, "annotations": annotations, "categories": cats}
