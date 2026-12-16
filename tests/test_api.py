from fastapi.testclient import TestClient

from labelforge.api import create_app
from labelforge.store import Store

ADMIN = {"Authorization": "Bearer admin-secret"}
ALICE = {"Authorization": "Bearer tok-alice"}
BOB = {"Authorization": "Bearer tok-bob"}


def client():
    app = create_app(Store(), tokens={"tok-alice": "alice", "tok-bob": "bob"}, admin_token="admin-secret")
    return TestClient(app)


def test_full_flow():
    c = client()
    r = c.post("/projects", headers=ADMIN, json={"name": "s", "task_type": "classification",
                                                 "labels": ["neg", "pos"], "overlap": 2, "gold_rate": 0})
    assert r.status_code == 201
    pid = r.json()["id"]
    r = c.post(f"/projects/{pid}/items", headers=ADMIN, json=[{"external_id": "a", "text": "good"}])
    (iid,) = r.json()["ids"]
    c.post(f"/projects/{pid}/predictions", headers=ADMIN,
           json=[{"item_id": iid, "model": "m", "payload": {"label": "pos"}, "scores": {"neg": 0.2, "pos": 0.8}}])

    for h in (ALICE, BOB):
        task = c.get(f"/projects/{pid}/next", headers=h).json()
        assert task["item"]["id"] == iid and task["prediction"]["payload"] == {"label": "pos"}
        assert "gold" not in task["item"]
        assert c.post(f"/items/{iid}/annotations", headers=h, json={"payload": {"label": "pos"}}).status_code == 201

    stats = c.get(f"/projects/{pid}/stats", headers=ADMIN).json()
    assert stats["progress"]["complete"] == 1
    export = c.get(f"/projects/{pid}/export", headers=ADMIN).text
    assert '"label": "pos"' in export


def test_auth_and_errors():
    c = client()
    assert c.post("/projects", json={}).status_code == 401
    assert c.post("/projects", headers=ALICE, json={}).status_code == 403
    pid = c.post("/projects", headers=ADMIN, json={"name": "s", "task_type": "classification", "labels": ["x"]}).json()["id"]
    (iid,) = c.post(f"/projects/{pid}/items", headers=ADMIN, json=[{"text": "t"}]).json()["ids"]
    assert c.post(f"/items/{iid}/annotations", headers=ALICE, json={"payload": {"label": "bad"}}).status_code == 422
    assert c.post(f"/items/{iid}/annotations", headers=ALICE, json={"payload": {"label": "x"}}).status_code == 201
    assert c.post(f"/items/{iid}/annotations", headers=ALICE, json={"payload": {"label": "x"}}).status_code == 409
    assert c.get("/projects/999/stats", headers=ADMIN).status_code == 404
