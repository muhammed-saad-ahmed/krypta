"""v2.5: detection confusion matrix (evaluation/metrics.py::confusion_matrix)."""
import numpy as np
import pytest

from evaluation.metrics import confusion_matrix


def _cell(cm, actual, predicted):
    i, j = cm["labels"].index(actual), cm["labels"].index(predicted)
    return cm["matrix"][i][j]


GT = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 100, 100]},
                {"label": "open_manhole", "bbox": [200, 200, 300, 300]}]}


def test_perfect_detections_are_all_diagonal():
    pred = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 100, 100], "confidence": 0.9},
                      {"label": "open_manhole", "bbox": [200, 200, 300, 300], "confidence": 0.8}]}
    cm = confusion_matrix(GT, pred)
    assert _cell(cm, "pothole", "pothole") == 1
    assert _cell(cm, "open_manhole", "open_manhole") == 1
    assert sum(map(sum, cm["matrix"])) == 2


def test_wrong_class_is_a_confusion_not_a_miss():
    pred = {"a.jpg": [{"label": "open_manhole", "bbox": [0, 0, 100, 100], "confidence": 0.9}]}
    cm = confusion_matrix(GT, pred)
    assert _cell(cm, "pothole", "open_manhole") == 1          # mixed up
    assert _cell(cm, "open_manhole", "background") == 1       # the real manhole was never found
    assert _cell(cm, "pothole", "background") == 0


def test_false_alarm_and_missed_object():
    pred = {"a.jpg": [{"label": "pothole", "bbox": [500, 500, 560, 560], "confidence": 0.7}]}
    cm = confusion_matrix(GT, pred)
    assert _cell(cm, "background", "pothole") == 1            # false alarm
    assert _cell(cm, "pothole", "background") == 1            # missed
    assert cm["per_class"]["pothole"]["false_alarms"] == 1
    assert cm["per_class"]["pothole"]["missed"] == 1


def test_duplicate_detection_counts_as_false_alarm():
    pred = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 100, 100], "confidence": 0.9},
                      {"label": "pothole", "bbox": [2, 2, 100, 100], "confidence": 0.8}]}
    cm = confusion_matrix(GT, pred)
    assert _cell(cm, "pothole", "pothole") == 1
    assert _cell(cm, "background", "pothole") == 1


def test_confidence_threshold_drops_weak_predictions():
    pred = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 100, 100], "confidence": 0.2}]}
    cm = confusion_matrix(GT, pred, conf_threshold=0.5)
    assert cm["n_pred"] == 0
    assert _cell(cm, "pothole", "background") == 1


def test_unknown_predicted_class_gets_own_column_and_empty_inputs_are_safe():
    pred = {"a.jpg": [{"label": "car", "bbox": [0, 0, 100, 100], "confidence": 0.9}]}
    cm = confusion_matrix(GT, pred)
    assert "car" in cm["labels"]
    assert _cell(cm, "pothole", "car") == 1
    empty = confusion_matrix({}, {})
    assert empty["labels"] == ["background"] and empty["matrix"] == [[0]]


def test_bad_threshold_rejected_and_invalid_boxes_counted():
    with pytest.raises(ValueError):
        confusion_matrix(GT, {}, iou_threshold=0)
    bad = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 0, 0], "confidence": 0.9}]}
    assert confusion_matrix(GT, bad)["invalid_boxes"] == 1


def test_matrix_row_and_column_sums_are_consistent():
    rng = np.random.default_rng(0)
    gt, pr = {}, {}
    for i in range(20):
        x, y = rng.integers(0, 400, 2)
        gt[f"{i}.jpg"] = [{"label": rng.choice(["pothole", "open_manhole"]), "bbox": [x, y, x + 60, y + 60]}]
        pr[f"{i}.jpg"] = [{"label": rng.choice(["pothole", "open_manhole"]), "bbox": [x + 3, y, x + 62, y + 60],
                           "confidence": float(rng.random())}]
    cm = confusion_matrix(gt, pr)
    m = np.array(cm["matrix"])
    assert m[:-1, :].sum() == cm["n_gt"]          # every GT box is in exactly one row
    assert m[:, :-1].sum() == cm["n_pred"]        # every prediction is in exactly one column
