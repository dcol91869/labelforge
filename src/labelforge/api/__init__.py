"""REST API (FastAPI).

Auth: a static bearer token per annotator / admin, configured via env (LABELFORGE_TOKENS="alice:tok1,bob:tok2")
and LABELFORGE_ADMIN_TOKEN. Swap for OIDC in production. The annotator identity is taken from the
token, never from the request body, so annotators cannot submit on someone else's behalf.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .. import __version__
from ..active import reprioritise
from ..consensus import progress, project_agreement, project_consensus
from ..export import to_coco, to_conll, to_jsonl
from ..models import AnnotationValidationError, ItemIn, ProjectConfig
from ..quality import annotator_report
from ..queue import AnnotatorPaused, next_task
from ..store import Conflict, NotFound, Store


class AnnotationIn(BaseModel):
    payload: dict[str, Any]
    seconds_spent: float | None = None


class PredictionIn(BaseModel):
    item_id: int
    model: str
    payload: dict[str, Any]
    scores: dict[str, float] | None = None


def _parse_tokens(raw: str) -> dict[str, str]:
    out = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        name, _, tok = pair.partition(":")
        if name and tok:
            out[tok] = name
    return out


def create_app(store: Store | None = None, tokens: dict[str, str] | None = None, admin_token: str | None = None) -> FastAPI:
    store = store or Store(os.environ.get("LABELFORGE_DB", "labelforge.db"))
    tokens = tokens if tokens is not None else _parse_tokens(os.environ.get("LABELFORGE_TOKENS", ""))
    admin_token = admin_token or os.environ.get("LABELFORGE_ADMIN_TOKEN")
    app = FastAPI(title="LabelForge", version=__version__)

    def _token(authorization: str = Header(default="")) -> str:
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "missing bearer token")
        return authorization[7:].strip()

    def annotator(tok: str = Depends(_token)) -> str:
        if tok in tokens:
            return tokens[tok]
        raise HTTPException(403, "unknown annotator token")

    def admin(tok: str = Depends(_token)) -> None:
        if not admin_token or tok != admin_token:
            raise HTTPException(403, "admin token required")

    def wrap(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except NotFound as e:
            raise HTTPException(404, str(e))
        except Conflict as e:
            raise HTTPException(409, str(e))
        except (AnnotationValidationError, ValueError) as e:
            raise HTTPException(422, str(e))
        except AnnotatorPaused as e:
            raise HTTPException(423, str(e))

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    # ---------------------------------------------------------------- admin
    @app.post("/projects", dependencies=[Depends(admin)], status_code=201)
    def create_project(cfg: ProjectConfig):
        return wrap(store.create_project, cfg)

    @app.get("/projects", dependencies=[Depends(admin)])
    def list_projects():
        return store.list_projects()

    @app.post("/projects/{pid}/items", dependencies=[Depends(admin)], status_code=201)
    def add_items(pid: int, items: list[ItemIn]):
        return {"ids": wrap(store.add_items, pid, items)}

    @app.post("/projects/{pid}/predictions", dependencies=[Depends(admin)])
    def add_predictions(pid: int, preds: list[PredictionIn]):
        for p in preds:
            if wrap(store.get_item, p.item_id).project_id != pid:
                raise HTTPException(422, f"item {p.item_id} not in project {pid}")
            wrap(store.set_prediction, p.item_id, p.model, p.payload, p.scores)
        return {"stored": len(preds)}

    @app.post("/projects/{pid}/reprioritise", dependencies=[Depends(admin)])
    def reprio(pid: int, strategy: Literal["entropy", "margin", "least_confidence"] = "entropy"):
        pr = wrap(reprioritise, store, pid, strategy)
        return {"updated": len(pr)}

    @app.get("/projects/{pid}/stats", dependencies=[Depends(admin)])
    def stats(pid: int):
        cons = wrap(project_consensus, store, pid)
        return {"progress": progress(store, pid), "agreement": project_agreement(store, pid),
                "annotators": annotator_report(store, pid, cons)}

    @app.get("/projects/{pid}/export", dependencies=[Depends(admin)])
    def export(pid: int, fmt: Literal["jsonl", "conll", "coco"] = "jsonl",
               include_raw: bool = False, min_confidence: float = 0.0):
        if fmt == "coco":
            return wrap(to_coco, store, pid)
        lines = wrap(lambda: list(to_conll(store, pid)) if fmt == "conll"
                     else list(to_jsonl(store, pid, include_raw, min_confidence)))
        return PlainTextResponse("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- annotator
    @app.get("/projects/{pid}/next")
    def get_next(pid: int, who: str = Depends(annotator)):
        a = wrap(next_task, store, pid, who)
        if a is None:
            return {"item": None, "message": "no work available"}
        p = store.get_project(pid)
        # is_gold deliberately NOT returned: annotators must not know which items are checks
        return {"item": a.item.model_dump(exclude={"gold", "priority"}), "lease_expires_at": a.lease_expires_at,
                "prediction": a.prediction, "task_type": p.task_type, "labels": p.labels,
                "instructions": p.instructions}

    @app.post("/items/{item_id}/annotations", status_code=201)
    def annotate(item_id: int, body: AnnotationIn, who: str = Depends(annotator)):
        return wrap(store.add_annotation, item_id, who, body.payload, body.seconds_spent)

    @app.post("/items/{item_id}/skip")
    def skip(item_id: int, who: str = Depends(annotator)):
        store.release(item_id, who)
        return {"released": item_id}

    return app


app = None  # created lazily by `labelforge serve`, or via `uvicorn labelforge.api:create_app --factory`
