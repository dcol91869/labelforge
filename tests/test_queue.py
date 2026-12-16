import pytest

from labelforge.models import ItemIn, ProjectConfig
from labelforge.queue import AnnotatorPaused, next_task, wilson_upper


def _items(store, pid, n, gold=0):
    return store.add_items(pid, [ItemIn(external_id=f"i{k}", text=f"t{k}",
                                        gold={"label": "pos"} if k < gold else None) for k in range(n)])


def test_overlap_respected(store, clf_project):
    (iid,) = _items(store, clf_project.id, 1)
    for who in ("a", "b"):
        t = next_task(store, clf_project.id, who)
        assert t.item.id == iid
        store.add_annotation(iid, who, {"label": "pos"})
    assert next_task(store, clf_project.id, "c") is None  # overlap=2 reached


def test_lease_blocks_others_beyond_overlap(store, clf_project):
    _items(store, clf_project.id, 1)
    assert next_task(store, clf_project.id, "a") is not None
    assert next_task(store, clf_project.id, "b") is not None  # second slot
    assert next_task(store, clf_project.id, "c") is None      # both slots leased


def test_same_lease_returned_on_refresh(store, clf_project):
    _items(store, clf_project.id, 3)
    first = next_task(store, clf_project.id, "a")
    again = next_task(store, clf_project.id, "a")
    assert first.item.id == again.item.id


def test_priority_order(store, clf_project):
    ids = _items(store, clf_project.id, 3)
    store.set_priorities({ids[2]: 5.0})
    assert next_task(store, clf_project.id, "a").item.id == ids[2]


def test_gold_never_leaks(store):
    p = store.create_project(ProjectConfig(name="g", task_type="classification", labels=["pos", "neg"], gold_rate=0.5))
    _items(store, p.id, 10, gold=5)
    seen_gold = False
    for _ in range(10):
        t = next_task(store, p.id, "a")
        if t is None:
            break
        assert t.item.gold is None
        seen_gold |= t.is_gold
        store.add_annotation(t.item.id, "a", {"label": "pos"})
    assert seen_gold


def test_bad_annotator_paused(store):
    p = store.create_project(ProjectConfig(name="g", task_type="classification", labels=["pos", "neg"],
                                           gold_rate=0.5, min_annotator_accuracy=0.8))
    ids = _items(store, p.id, 30, gold=12)
    for iid in ids[:12]:
        store.add_annotation(iid, "spammer", {"label": "neg"})  # all gold answers are "pos"
    with pytest.raises(AnnotatorPaused):
        next_task(store, p.id, "spammer")


def test_wilson_bound_is_lenient_with_few_checks():
    assert wilson_upper(0.6, 5) > 0.8      # 3/5 is not enough evidence to pause
    assert wilson_upper(0.3, 20) < 0.6     # 6/20 is
