"""Domain models and per-task-type payload validation.

Supported task types
--------------------
classification  one label per item                      {"label": "spam"}
multilabel      zero or more labels per item             {"labels": ["toxic", "insult"]}
ner             labelled character spans over item text  {"spans": [{"start": 0, "end": 5, "label": "PER"}]}
bbox            labelled boxes over an image             {"boxes": [{"x": 10, "y": 20, "w": 50, "h": 40, "label": "car"}]}
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from itertools import pairwise
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    MULTILABEL = "multilabel"
    NER = "ner"
    BBOX = "bbox"


class AnnotationValidationError(ValueError):
    pass


class ProjectConfig(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    task_type: TaskType
    labels: list[str] = Field(min_length=1)
    instructions: str = ""
    overlap: int = Field(default=2, ge=1, le=10, description="annotators required per item")
    gold_rate: float = Field(default=0.1, ge=0.0, le=0.5, description="share of served tasks that are gold checks")
    lease_minutes: int = Field(default=30, ge=1, le=24 * 60)
    min_annotator_accuracy: float = Field(default=0.7, ge=0.0, le=1.0)

    @field_validator("labels")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("labels must be unique")
        return v


class Project(ProjectConfig):
    id: int
    created_at: datetime


class ItemIn(BaseModel):
    external_id: str | None = None
    text: str | None = None
    image_url: str | None = None
    image_width: int | None = None
    image_height: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    gold: dict[str, Any] | None = None  # known-correct payload for quality checks

    @model_validator(mode="after")
    def _has_content(self) -> ItemIn:
        if not self.text and not self.image_url:
            raise ValueError("an item needs text or image_url")
        return self


class Item(ItemIn):
    id: int
    project_id: int
    priority: float = 0.0
    created_at: datetime


class Annotation(BaseModel):
    id: int
    item_id: int
    annotator: str
    payload: dict[str, Any]
    seconds_spent: float | None = None
    created_at: datetime


# --------------------------------------------------------------------------- payload validation

def _check_label(label: Any, labels: set[str]) -> str:
    if not isinstance(label, str) or label not in labels:
        raise AnnotationValidationError(f"unknown label {label!r}; allowed: {sorted(labels)}")
    return label


def validate_payload(task_type: TaskType, labels: list[str], payload: dict[str, Any], item: ItemIn) -> dict[str, Any]:
    """Return a normalised payload or raise AnnotationValidationError."""
    allowed = set(labels)
    if not isinstance(payload, dict):
        raise AnnotationValidationError("payload must be an object")

    if task_type is TaskType.CLASSIFICATION:
        return {"label": _check_label(payload.get("label"), allowed)}

    if task_type is TaskType.MULTILABEL:
        raw = payload.get("labels")
        if not isinstance(raw, list):
            raise AnnotationValidationError("multilabel payload needs a 'labels' list")
        return {"labels": sorted({_check_label(lbl, allowed) for lbl in raw})}

    if task_type is TaskType.NER:
        if item.text is None:
            raise AnnotationValidationError("NER requires a text item")
        raw = payload.get("spans")
        if not isinstance(raw, list):
            raise AnnotationValidationError("ner payload needs a 'spans' list")
        spans = []
        for s in raw:
            try:
                start, end = int(s["start"]), int(s["end"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AnnotationValidationError(f"bad span {s!r}") from exc
            if not 0 <= start < end <= len(item.text):
                raise AnnotationValidationError(f"span {start}:{end} outside text of length {len(item.text)}")
            spans.append({"start": start, "end": end, "label": _check_label(s.get("label"), allowed)})
        spans.sort(key=lambda s: (s["start"], s["end"]))
        for a, b in pairwise(spans):
            if b["start"] < a["end"]:
                raise AnnotationValidationError(f"overlapping spans {a} and {b}")
        return {"spans": spans}

    if task_type is TaskType.BBOX:
        raw = payload.get("boxes")
        if not isinstance(raw, list):
            raise AnnotationValidationError("bbox payload needs a 'boxes' list")
        boxes = []
        for b in raw:
            try:
                x, y, w, h = (float(b[k]) for k in ("x", "y", "w", "h"))
            except (KeyError, TypeError, ValueError) as exc:
                raise AnnotationValidationError(f"bad box {b!r}") from exc
            if w <= 0 or h <= 0 or x < 0 or y < 0:
                raise AnnotationValidationError(f"box {b!r} has non-positive size or negative origin")
            if item.image_width and x + w > item.image_width + 1e-6:
                raise AnnotationValidationError(f"box {b!r} exceeds image width {item.image_width}")
            if item.image_height and y + h > item.image_height + 1e-6:
                raise AnnotationValidationError(f"box {b!r} exceeds image height {item.image_height}")
            boxes.append({"x": x, "y": y, "w": w, "h": h, "label": _check_label(b.get("label"), allowed)})
        return {"boxes": boxes}

    raise AnnotationValidationError(f"unsupported task type {task_type}")  # pragma: no cover
