import json

import pytest

from labelforge import active
from labelforge.consensus import progress, project_agreement, project_consensus
from labelforge.export import to_coco, to_conll, to_jsonl
from labelforge.models import ItemIn, ProjectConfig


def test_uncertainty_functions():
    assert active.entropy({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)
    assert active.entropy({"a": 1.0, "b": 0.0}) == pytest.approx(0.0)
    assert active.margin({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)
    assert active.least_confidence({"a": 0.9, "b": 0.1}) == pytest.approx(0.1)


def test_reprioritise_uses_predictions_and_disagreement(store, clf_project):
    ids = store.add_items(clf_project.id, [ItemIn(text=f"t{i}") for i in range(3)])
    store.set_prediction(ids[0], "m1", {"label": "pos"}, {"neg": 0.02, "neu": 0.03, "pos": 0.95})
    store.set_prediction(ids[1], "m1", {"label": "neu"}, {"neg": 0.33, "neu": 0.34, "pos": 0.33})
    store.add_annotation(ids[2], "a", {"label": "pos"})
    store.add_annotation(ids[2], "b", {"label": "neg"})
    pr = active.reprioritise(store, clf_project.id)
    assert pr[ids[1]] > pr[ids[0]]
    assert pr[ids[2]] > 0


def test_jsonl_export_and_stats(store, clf_project):
    ids = store.add_items(clf_project.id, [ItemIn(external_id=f"r{i}", text=f"t{i}") for i in range(2)])
    for who in ("a", "b"):
        store.add_annotation(ids[0], who, {"label": "pos"})
    store.add_annotation(ids[1], "a", {"label": "neg"})
    store.add_annotation(ids[1], "b", {"label": "neu"})  # tie -> unresolved
    rows = [json.loads(l) for l in to_jsonl(store, clf_project.id, include_raw=True)]
    assert [r["id"] for r in rows] == ["r0"] and rows[0]["label"]["label"] == "pos"
    assert progress(store, clf_project.id)["complete"] == 2
    assert project_agreement(store, clf_project.id)["items_with_overlap"] == 2


def test_conll_export(store):
    p = store.create_project(ProjectConfig(name="ner", task_type="ner", labels=["ORG", "DATE"], overlap=2, gold_rate=0))
    text = "Acme Pty Ltd signed on 1 March"
    (iid,) = store.add_items(p.id, [ItemIn(external_id="c1", text=text)])
    spans = {"spans": [{"start": 0, "end": 12, "label": "ORG"}, {"start": 23, "end": 30, "label": "DATE"}]}
    store.add_annotation(iid, "a", spans)
    store.add_annotation(iid, "b", spans)
    out = "".join(to_conll(store, p.id))
    assert "Acme\tB-ORG\nPty\tI-ORG\nLtd\tI-ORG\nsigned\tO\non\tO\n1\tB-DATE\nMarch\tI-DATE" in out


def test_coco_export(store):
    p = store.create_project(ProjectConfig(name="det", task_type="bbox", labels=["car", "person"], overlap=2, gold_rate=0))
    (iid,) = store.add_items(p.id, [ItemIn(image_url="a.jpg", image_width=100, image_height=100)])
    store.add_annotation(iid, "a", {"boxes": [{"x": 10, "y": 10, "w": 20, "h": 20, "label": "car"}]})
    store.add_annotation(iid, "b", {"boxes": [{"x": 12, "y": 10, "w": 20, "h": 20, "label": "car"}]})
    coco = to_coco(store, p.id)
    assert coco["annotations"][0]["bbox"] == [11.0, 10.0, 20.0, 20.0]
    assert coco["categories"][0] == {"id": 1, "name": "car"}


def test_dawid_skene_used_with_three_plus_annotators(store):
    p = store.create_project(ProjectConfig(name="c", task_type="classification", labels=["x", "y"], overlap=3, gold_rate=0))
    ids = store.add_items(p.id, [ItemIn(text=f"t{i}") for i in range(5)])
    for iid in ids:
        for who in ("a", "b", "c"):
            store.add_annotation(iid, who, {"label": "x"})
    cons = project_consensus(store, p.id)
    assert all(c["method"] == "dawid_skene" and c["label"] == "x" for c in cons.values())
