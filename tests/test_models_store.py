import pytest

from labelforge.models import AnnotationValidationError, ItemIn, ProjectConfig, TaskType, validate_payload
from labelforge.store import Conflict, Store


def test_classification_rejects_unknown_label():
    with pytest.raises(AnnotationValidationError):
        validate_payload(TaskType.CLASSIFICATION, ["a", "b"], {"label": "z"}, ItemIn(text="x"))


def test_ner_validates_bounds_and_overlap():
    item = ItemIn(text="Alice met Bob")
    ok = validate_payload(TaskType.NER, ["PER"], {"spans": [{"start": 10, "end": 13, "label": "PER"},
                                                           {"start": 0, "end": 5, "label": "PER"}]}, item)
    assert [s["start"] for s in ok["spans"]] == [0, 10]  # sorted
    with pytest.raises(AnnotationValidationError):
        validate_payload(TaskType.NER, ["PER"], {"spans": [{"start": 0, "end": 99, "label": "PER"}]}, item)
    with pytest.raises(AnnotationValidationError):
        validate_payload(TaskType.NER, ["PER"], {"spans": [{"start": 0, "end": 5, "label": "PER"},
                                                          {"start": 3, "end": 8, "label": "PER"}]}, item)


def test_bbox_must_fit_image():
    item = ItemIn(image_url="x.jpg", image_width=100, image_height=100)
    validate_payload(TaskType.BBOX, ["car"], {"boxes": [{"x": 0, "y": 0, "w": 100, "h": 50, "label": "car"}]}, item)
    with pytest.raises(AnnotationValidationError):
        validate_payload(TaskType.BBOX, ["car"], {"boxes": [{"x": 50, "y": 0, "w": 60, "h": 5, "label": "car"}]}, item)


def test_multilabel_dedupes():
    out = validate_payload(TaskType.MULTILABEL, ["a", "b"], {"labels": ["b", "a", "b"]}, ItemIn(text="t"))
    assert out == {"labels": ["a", "b"]}


def test_item_needs_content():
    with pytest.raises(ValueError):
        ItemIn()


def test_project_labels_unique():
    with pytest.raises(ValueError):
        ProjectConfig(name="p", task_type="classification", labels=["a", "a"])


def test_store_roundtrip_and_duplicates(store, clf_project):
    ids = store.add_items(clf_project.id, [ItemIn(external_id="e1", text="hello", gold={"label": "pos"})])
    assert store.get_item(ids[0]).gold == {"label": "pos"}
    with pytest.raises(Conflict):
        store.add_items(clf_project.id, [ItemIn(external_id="e1", text="again")])
    store.add_annotation(ids[0], "alice", {"label": "neg"})
    with pytest.raises(Conflict):
        store.add_annotation(ids[0], "alice", {"label": "pos"})


def test_invalid_gold_rejected_on_import(store, clf_project):
    with pytest.raises(AnnotationValidationError):
        store.add_items(clf_project.id, [ItemIn(text="x", gold={"label": "nope"})])


def test_file_backed_store(tmp_path):
    s = Store(tmp_path / "lf.db")
    p = s.create_project(ProjectConfig(name="p", task_type="classification", labels=["a"]))
    assert Store(tmp_path / "lf.db").get_project(p.id).name == "p"
