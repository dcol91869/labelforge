"""SQLite persistence. One file, WAL mode, foreign keys on, no ORM.

SQLite comfortably handles millions of items for a single team; the Store interface is small so a
Postgres implementation can be dropped in for multi-node deployments.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .models import (
    Annotation,
    Item,
    ItemIn,
    Project,
    ProjectConfig,
    TaskType,
    utcnow,
    validate_payload,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    config TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    external_id TEXT,
    data TEXT NOT NULL,
    gold TEXT,
    priority REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_items_project_priority ON items(project_id, priority DESC);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    annotator TEXT NOT NULL,
    payload TEXT NOT NULL,
    seconds_spent REAL,
    created_at TEXT NOT NULL,
    UNIQUE(item_id, annotator)
);
CREATE INDEX IF NOT EXISTS idx_annotations_item ON annotations(item_id);
CREATE TABLE IF NOT EXISTS leases (
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    annotator TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (item_id, annotator)
);
CREATE TABLE IF NOT EXISTS predictions (
    item_id INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    payload TEXT NOT NULL,
    scores TEXT,
    created_at TEXT NOT NULL
);
"""


class NotFound(LookupError):
    pass


class Conflict(RuntimeError):
    pass


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if str(path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ helpers
    def _q(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(args)).fetchall()

    def _x(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(args))

    def transaction(self):
        store = self

        class _Tx:
            def __enter__(self):
                store._lock.acquire()
                store._conn.execute("BEGIN IMMEDIATE")

            def __exit__(self, exc_type, *_):
                try:
                    store._conn.execute("ROLLBACK" if exc_type else "COMMIT")
                finally:
                    store._lock.release()

        return _Tx()

    # ------------------------------------------------------------------ projects
    def create_project(self, cfg: ProjectConfig) -> Project:
        now = utcnow()
        cur = self._x("INSERT INTO projects(config, created_at) VALUES (?, ?)", (cfg.model_dump_json(), now.isoformat()))
        return Project(id=cur.lastrowid, created_at=now, **cfg.model_dump())

    def get_project(self, project_id: int) -> Project:
        rows = self._q("SELECT * FROM projects WHERE id = ?", (project_id,))
        if not rows:
            raise NotFound(f"project {project_id}")
        r = rows[0]
        return Project(id=r["id"], created_at=datetime.fromisoformat(r["created_at"]), **json.loads(r["config"]))

    def list_projects(self) -> list[Project]:
        return [self.get_project(r["id"]) for r in self._q("SELECT id FROM projects ORDER BY id")]

    # ------------------------------------------------------------------ items
    def add_items(self, project_id: int, items: Iterable[ItemIn]) -> list[int]:
        project = self.get_project(project_id)
        ids: list[int] = []
        now = utcnow().isoformat()
        with self.transaction():
            for it in items:
                if it.gold is not None:
                    it = it.model_copy(update={"gold": validate_payload(project.task_type, project.labels, it.gold, it)})
                data = it.model_dump(exclude={"gold", "external_id"})
                try:
                    cur = self._conn.execute(
                        "INSERT INTO items(project_id, external_id, data, gold, created_at) VALUES (?,?,?,?,?)",
                        (project_id, it.external_id, json.dumps(data),
                         json.dumps(it.gold) if it.gold is not None else None, now),
                    )
                except sqlite3.IntegrityError as exc:
                    raise Conflict(f"duplicate external_id {it.external_id!r}") from exc
                ids.append(cur.lastrowid)
        return ids

    def _row_to_item(self, r: sqlite3.Row) -> Item:
        data = json.loads(r["data"])
        return Item(
            id=r["id"], project_id=r["project_id"], external_id=r["external_id"], priority=r["priority"],
            created_at=datetime.fromisoformat(r["created_at"]),
            gold=json.loads(r["gold"]) if r["gold"] else None, **data,
        )

    def get_item(self, item_id: int) -> Item:
        rows = self._q("SELECT * FROM items WHERE id = ?", (item_id,))
        if not rows:
            raise NotFound(f"item {item_id}")
        return self._row_to_item(rows[0])

    def list_items(self, project_id: int) -> list[Item]:
        return [self._row_to_item(r) for r in self._q("SELECT * FROM items WHERE project_id = ? ORDER BY id", (project_id,))]

    def set_priorities(self, priorities: dict[int, float]) -> None:
        with self.transaction():
            self._conn.executemany("UPDATE items SET priority = ? WHERE id = ?", [(p, i) for i, p in priorities.items()])

    # ------------------------------------------------------------------ annotations
    def add_annotation(self, item_id: int, annotator: str, payload: dict[str, Any],
                       seconds_spent: float | None = None) -> Annotation:
        item = self.get_item(item_id)
        project = self.get_project(item.project_id)
        clean = validate_payload(project.task_type, project.labels, payload, item)
        now = utcnow()
        with self.transaction():
            try:
                cur = self._conn.execute(
                    "INSERT INTO annotations(item_id, annotator, payload, seconds_spent, created_at) VALUES (?,?,?,?,?)",
                    (item_id, annotator, json.dumps(clean), seconds_spent, now.isoformat()),
                )
            except sqlite3.IntegrityError as exc:
                raise Conflict(f"{annotator} already annotated item {item_id}") from exc
            self._conn.execute("DELETE FROM leases WHERE item_id = ? AND annotator = ?", (item_id, annotator))
        return Annotation(id=cur.lastrowid, item_id=item_id, annotator=annotator, payload=clean,
                          seconds_spent=seconds_spent, created_at=now)

    def annotations_for_project(self, project_id: int) -> list[Annotation]:
        rows = self._q(
            "SELECT a.* FROM annotations a JOIN items i ON i.id = a.item_id WHERE i.project_id = ? ORDER BY a.id",
            (project_id,),
        )
        return [
            Annotation(id=r["id"], item_id=r["item_id"], annotator=r["annotator"], payload=json.loads(r["payload"]),
                       seconds_spent=r["seconds_spent"], created_at=datetime.fromisoformat(r["created_at"]))
            for r in rows
        ]

    # ------------------------------------------------------------------ leases
    def purge_expired_leases(self) -> None:
        self._x("DELETE FROM leases WHERE expires_at < ?", (utcnow().isoformat(),))

    def lease(self, item_id: int, annotator: str, minutes: int) -> datetime:
        exp = utcnow() + timedelta(minutes=minutes)
        self._x("INSERT OR REPLACE INTO leases(item_id, annotator, expires_at) VALUES (?,?,?)",
                (item_id, annotator, exp.isoformat()))
        return exp

    def release(self, item_id: int, annotator: str) -> None:
        self._x("DELETE FROM leases WHERE item_id = ? AND annotator = ?", (item_id, annotator))

    # ------------------------------------------------------------------ predictions (model pre-annotations)
    def set_prediction(self, item_id: int, model: str, payload: dict[str, Any], scores: dict[str, float] | None) -> None:
        item = self.get_item(item_id)
        project = self.get_project(item.project_id)
        clean = validate_payload(project.task_type, project.labels, payload, item)
        self._x(
            "INSERT OR REPLACE INTO predictions(item_id, model, payload, scores, created_at) VALUES (?,?,?,?,?)",
            (item_id, model, json.dumps(clean), json.dumps(scores) if scores else None, utcnow().isoformat()),
        )

    def get_prediction(self, item_id: int) -> dict[str, Any] | None:
        rows = self._q("SELECT * FROM predictions WHERE item_id = ?", (item_id,))
        if not rows:
            return None
        r = rows[0]
        return {"model": r["model"], "payload": json.loads(r["payload"]),
                "scores": json.loads(r["scores"]) if r["scores"] else None}

    def predictions_for_project(self, project_id: int) -> dict[int, dict[str, Any]]:
        rows = self._q(
            "SELECT p.* FROM predictions p JOIN items i ON i.id = p.item_id WHERE i.project_id = ?", (project_id,)
        )
        return {r["item_id"]: {"model": r["model"], "payload": json.loads(r["payload"]),
                               "scores": json.loads(r["scores"]) if r["scores"] else None} for r in rows}

    # ------------------------------------------------------------------ raw access for the queue
    def candidate_rows(self, project_id: int, annotator: str, overlap: int, gold: bool, limit: int = 50) -> list[sqlite3.Row]:
        """Items this annotator hasn't done, still needing labels, not leased up to the overlap."""
        gold_clause = "i.gold IS NOT NULL" if gold else "i.gold IS NULL"
        need = "1=1" if gold else "(SELECT COUNT(*) FROM annotations a WHERE a.item_id = i.id) + " \
                                  "(SELECT COUNT(*) FROM leases l WHERE l.item_id = i.id AND l.annotator != ?) < ?"
        args: list[Any] = [project_id, annotator, annotator]
        if not gold:
            args += [annotator, overlap]
        args.append(limit)
        return self._q(
            f"""
            SELECT i.* FROM items i
            WHERE i.project_id = ? AND {gold_clause}
              AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.item_id = i.id AND a.annotator = ?)
              AND NOT EXISTS (SELECT 1 FROM leases l WHERE l.item_id = i.id AND l.annotator = ?)
              AND {need}
            ORDER BY i.priority DESC, i.id ASC
            LIMIT ?
            """,
            args,
        )

    def existing_lease(self, project_id: int, annotator: str) -> sqlite3.Row | None:
        rows = self._q(
            "SELECT i.* FROM leases l JOIN items i ON i.id = l.item_id "
            "WHERE i.project_id = ? AND l.annotator = ? AND l.expires_at >= ? ORDER BY l.expires_at LIMIT 1",
            (project_id, annotator, utcnow().isoformat()),
        )
        return rows[0] if rows else None

    def count_annotations_by(self, project_id: int, annotator: str) -> int:
        return self._q(
            "SELECT COUNT(*) c FROM annotations a JOIN items i ON i.id = a.item_id WHERE i.project_id = ? AND a.annotator = ?",
            (project_id, annotator),
        )[0]["c"]

    def row_to_item(self, r: sqlite3.Row) -> Item:
        return self._row_to_item(r)

    def task_type(self, project_id: int) -> TaskType:
        return self.get_project(project_id).task_type
