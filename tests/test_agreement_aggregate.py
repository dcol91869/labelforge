import random

import pytest

from labelforge import aggregate, agreement


def test_cohen_kappa_known_value():
    # Classic example: po=0.7, pe=0.5 -> kappa=0.4
    a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert agreement.cohen_kappa(a, b) == pytest.approx(0.4)


def test_fleiss_kappa_wikipedia_example():
    # Fleiss (1971) / Wikipedia worked example: kappa ≈ 0.210
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    ratings = [[c for c, n in enumerate(row) for _ in range(n)] for row in table]
    assert agreement.fleiss_kappa(ratings) == pytest.approx(0.210, abs=1e-3)


def test_krippendorff_perfect_and_missing_data():
    units = {1: {"a": "x", "b": "x"}, 2: {"a": "y", "b": "y", "c": "y"}, 3: {"a": "x"}}
    assert agreement.krippendorff_alpha(units) == pytest.approx(1.0)


def test_krippendorff_matches_fleiss_on_complete_data_large_n():
    rng = random.Random(0)
    units = {i: {a: rng.choice("xyz") if rng.random() < 0.3 else "x" for a in "abc"} for i in range(2000)}
    k = agreement.fleiss_kappa([list(u.values()) for u in units.values()])
    a = agreement.krippendorff_alpha(units)
    assert a == pytest.approx(k, abs=0.01)


def test_span_f1():
    s = {1: {"a": {"spans": [{"start": 0, "end": 3, "label": "P"}]},
             "b": {"spans": [{"start": 0, "end": 3, "label": "P"}, {"start": 5, "end": 7, "label": "D"}]}}}
    assert agreement.span_f1(s) == pytest.approx(2 / 3)


def test_iou_and_bbox_agreement():
    a = {"x": 0, "y": 0, "w": 10, "h": 10, "label": "car"}
    b = {"x": 5, "y": 0, "w": 10, "h": 10, "label": "car"}
    assert agreement.iou(a, b) == pytest.approx(50 / 150)
    res = agreement.bbox_agreement({1: {"p": {"boxes": [a]}, "q": {"boxes": [dict(a, x=1)]}}})
    assert res["f1"] == 1.0 and res["mean_iou"] > 0.8


def test_majority_vote_tie_unresolved_and_weighted():
    out = aggregate.majority_vote({1: {"a": "x", "b": "y"}})
    assert out[1]["resolved"] is False
    out = aggregate.majority_vote({1: {"a": "x", "b": "y"}}, {"a": 0.9, "b": 0.6})
    assert out[1]["label"] == "x"


def test_dawid_skene_beats_majority_with_spammers():
    rng = random.Random(1)
    labels = ["a", "b", "c"]
    skill = {"e": 0.95, "g": 0.85, "o": 0.75, "s1": 0.34, "s2": 0.34}
    truth = {i: rng.choice(labels) for i in range(400)}
    votes = {i: {a: (t if rng.random() < skill[a] else rng.choice([l for l in labels if l != t]))
                 for a in rng.sample(list(skill), 3)} for i, t in truth.items()}
    mv = aggregate.majority_vote(votes)
    ds = aggregate.dawid_skene(votes, labels)
    acc_mv = sum(mv[i]["label"] == t for i, t in truth.items()) / len(truth)
    acc_ds = sum(ds["labels"][i] == t for i, t in truth.items()) / len(truth)
    assert acc_ds > acc_mv + 0.05
    assert ds["annotator_accuracy"]["e"] > ds["annotator_accuracy"]["s1"] + 0.4


def test_span_and_bbox_consensus():
    sp = aggregate.span_consensus({1: {"a": [{"start": 0, "end": 3, "label": "P"}],
                                       "b": [{"start": 0, "end": 3, "label": "P"}],
                                       "c": [{"start": 4, "end": 6, "label": "D"}]}})
    assert sp[1]["spans"] == [{"start": 0, "end": 3, "label": "P"}]
    box = {"x": 10, "y": 10, "w": 20, "h": 20, "label": "car"}
    bc = aggregate.bbox_consensus({1: {"a": [box], "b": [dict(box, x=12)], "c": [dict(box, label="cyclist")]}})
    assert len(bc[1]["boxes"]) == 1 and bc[1]["boxes"][0]["x"] == 11.0 and bc[1]["dropped_clusters"] == 1


def test_multilabel_vote():
    out = aggregate.multilabel_vote({1: {"a": ["x", "y"], "b": ["x"], "c": ["x", "z"]}})
    assert out[1]["labels"] == ["x"]
