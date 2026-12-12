"""v2.6 hardening: missing/NaN data, upload limits, tracker/cluster edge cases, saved-prediction evaluation."""
import io
import json
import math
import os

import numpy as np
import pytest

import config
from computer_vision import preprocessing as pp
from computer_vision.tracking import track
from evaluation.metrics import evaluate_saved_predictions, normalize_ground_truth
from experiments import tracker
from geospatial.clustering import cluster_observations, haversine_m
from risk_engine.scoring import road_health, risk_score
from risk_engine.traffic import density_level
from scripts.generate_sample_eval import make_sample

NAN = float("nan")


# ---------------------------------------------------------------- scoring: a blank cell must never become "maximum risk"
def test_nan_severity_is_neutral_not_maximum():
    r = risk_score({"type": "pothole", "severity": NAN, "traffic_exposure": 0.2})
    assert r["components"]["severity"] == 0.5


def test_missing_values_do_not_crash_risk_score():
    r = risk_score({"n_observations": NAN, "traffic_exposure": NAN, "severity": None}, rainfall_mm=None)
    assert 0 <= r["score"] <= 100
    assert any("traffic exposure unknown" in n for n in r["uncertainty_notes"])
    assert r["components"]["recurrence"] == 0.0


def test_negative_rain_and_zero_observations_are_clamped():
    r = risk_score({"n_observations": 0}, rainfall_mm=-50)
    assert r["components"]["environment"] == 0.0 and r["components"]["recurrence"] == 0.0


def test_road_health_ignores_none_and_clamps():
    assert road_health({"surface": None, "drainage": 500, "cleanliness": -20}) <= 100
    assert road_health({}) == 50.0


# ---------------------------------------------------------------- traffic density
@pytest.mark.parametrize("n,label", [(0, "Low"), (4, "Low"), (4.5, "Low"), (5, "Moderate"), (10.9, "Moderate"),
                                     (11, "High"), (21, "Severe"), (10 ** 9, "Severe"), (-3, "Low")])
def test_density_level_bands_including_fractions_and_negatives(n, label):
    assert density_level(n) == label


def test_density_level_rejects_nan_and_non_numbers():
    for bad in (NAN, None, "many"):
        with pytest.raises(ValueError):
            density_level(bad)


# ---------------------------------------------------------------- clustering
def test_cluster_accepts_string_coordinates_and_missing_type():
    out = cluster_observations([{"type": "pothole", "lat": "24.9", "lon": "67.0"},
                                {"type": "pothole", "lat": 24.9, "lon": 67.0},
                                {"lat": 24.95, "lon": 67.05}])
    assert len(out) == 2 and out[0]["members"] == [0, 1] and out[1]["type"] == "unknown"


def test_haversine_never_raises_on_antipodes():
    assert haversine_m((0, 0), (0, 180)) == pytest.approx(math.pi * 6371000.0, rel=1e-6)
    assert haversine_m((10, 0), (-10, 180)) > 0


# ---------------------------------------------------------------- tracker
def test_two_objects_in_one_frame_are_two_tracks():
    f = [{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9},
         {"label": "pothole", "bbox": [1, 1, 11, 11], "confidence": .8}]
    assert len(track([f])) == 2


def test_same_object_over_frames_is_still_one_track():
    frames = [[{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9}],
              [{"label": "pothole", "bbox": [1, 0, 11, 10], "confidence": .8}],
              [{"label": "pothole", "bbox": [2, 0, 12, 10], "confidence": .7}]]
    t = track(frames)
    assert len(t) == 1 and len(t[0]["confs"]) == 3


# ---------------------------------------------------------------- experiment log survives corruption
def test_corrupt_experiment_log_is_quarantined_not_fatal(tmp_path, monkeypatch):
    log = tmp_path / "log.json"
    log.write_text("{ this is not json")
    monkeypatch.setattr(tracker, "LOG_PATH", str(log))
    assert tracker.list_experiments() == []
    assert (tmp_path / "log.json.corrupt").exists()
    tracker.log_experiment("a", "m", "v1", {}, {"map": 0.1})
    assert len(tracker.list_experiments()) == 1


# ---------------------------------------------------------------- upload limits
@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_decompression_bomb_image_is_refused_before_decoding():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("1", (10000, 10000)).save(buf, "PNG")                      # ~100 MP, tiny file
    assert len(buf.getvalue()) < config.MAX_IMAGE_MB * 1024 * 1024
    with pytest.raises(pp.InvalidInput, match="too large"):
        pp.decode_image(buf.getvalue())


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_image_beyond_pillows_own_limit_is_also_refused():
    from PIL import Image
    buf = io.BytesIO()
    Image.MAX_IMAGE_PIXELS = None                                        # let the test file be written
    try:
        Image.new("1", (20000, 10000)).save(buf, "PNG")                  # 200 MP > PIL's 179 MP hard error
    finally:
        Image.MAX_IMAGE_PIXELS = 89478485
    with pytest.raises(pp.InvalidInput, match="too large"):
        pp.decode_image(buf.getvalue())


def test_normal_and_corrupt_images_still_behave():
    import cv2
    ok, png = cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))
    assert pp.decode_image(png.tobytes()).shape == (20, 30, 3)
    for bad in (b"", b"not an image"):
        with pytest.raises(pp.InvalidInput):
            pp.decode_image(bad)


def test_eval_count_and_json_limits():
    pp.validate_eval_count(config.MAX_EVAL_FILES)
    with pytest.raises(pp.InvalidInput):
        pp.validate_eval_count(config.MAX_EVAL_FILES + 1)
    with pytest.raises(pp.InvalidInput):
        pp.validate_json_upload(0)
    with pytest.raises(pp.InvalidInput):
        pp.validate_json_upload(config.MAX_JSON_MB * 1024 * 1024 + 1)
    pp.validate_json_upload(1024)


# ---------------------------------------------------------------- evaluating saved predictions
def test_saved_predictions_with_condition_style_ground_truth():
    gt = {"a.jpg": {"annotations": [{"label": "pothole", "bbox": [0, 0, 10, 10]}], "conditions": ["rain"]}, "b.jpg": []}
    pr = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9}]}
    r = evaluate_saved_predictions(gt, pr)
    assert r["map"]["map_50"] == pytest.approx(1.0)
    assert r["n_images"] == 1 and r["n_matched_images"] == 1
    assert normalize_ground_truth(gt)["a.jpg"][0]["label"] == "pothole"


def test_saved_predictions_with_no_filename_overlap_returns_none_not_zero():
    gt = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10]}]}
    pr = {"zzz.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9}]}
    assert evaluate_saved_predictions(gt, pr) is None


def test_saved_predictions_report_extra_prediction_images():
    gt = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10]}]}
    pr = {"a.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9}],
          "extra.jpg": [{"label": "pothole", "bbox": [0, 0, 10, 10], "confidence": .9}]}
    r = evaluate_saved_predictions(gt, pr)
    assert r["unmatched_prediction_images"] == ["extra.jpg"]
    assert r["confusion"]["per_class"]["pothole"]["false_alarms"] == 1


def test_synthetic_sample_is_deterministic_and_realistic():
    g1, p1 = make_sample()
    g2, p2 = make_sample()
    assert g1 == g2 and p1 == p2
    r = evaluate_saved_predictions(g1, p1)
    assert 0.3 < r["map"]["map_50"] < 0.95                 # imperfect on purpose: misses, mix-ups, false alarms
    m = np.array(r["confusion"]["matrix"])
    assert m[-1].sum() > 0 and m[:, -1].sum() > 0          # has false alarms AND misses
    assert np.trace(m[:-1, :-1]) < m[:-1, :-1].sum()       # has at least one class mix-up


def test_committed_sample_files_match_the_generator():
    g, p = make_sample()
    assert json.load(open("data/samples/synthetic_ground_truth.json")) == g
    assert json.load(open("data/samples/synthetic_predictions.json")) == p


# ---------------------------------------------------------------- the Model Lab page itself
def test_model_lab_page_runs_with_the_synthetic_sample():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "app.py"), default_timeout=120)
    at.session_state["active_page"] = "Model Lab"
    at.run()
    assert not at.exception
    at.checkbox(key="sp_sample").check().run()
    assert not at.exception
    assert any("SYNTHETIC SAMPLE" in w.value for w in at.warning)
    assert len(at.dataframe) >= 1


# ---------------------------------------------------------------- fusion helpers: NaN must never become maximum evidence
def test_fusion_helpers_treat_nan_as_no_evidence():
    from risk_engine import fusion
    assert fusion.noisy_or([NAN, 0.5]) == pytest.approx(0.5)
    assert fusion.band(NAN) == 1
    assert fusion._clip01(None) == 0.0 and fusion._clip01("x") == 0.0
    assert fusion.decay(NAN, 24) == 0.0                 # unknown age earns no credit
    assert fusion.decay(5, 0) == 0.0 and fusion.decay(0, 0) == 1.0
    assert fusion.decay(-3, 24) == 1.0                  # future-dated evidence is not boosted
    assert fusion.geo_precision_factor(NAN) == fusion.geo_precision_factor(None)
    assert fusion.geo_precision_factor(-5) == 1.0


def test_satellite_clip_nan_is_zero_not_certain_flood():
    from geospatial import satellite
    assert satellite._clip01(NAN) == 0.0 and satellite._clip01(2.0) == 1.0 and satellite._clip01(-1.0) == 0.0


# ---------------------------------------------------------------- ONNX detector accepts the usual image layouts
def test_onnx_detector_accepts_gray_bgra_and_rejects_empty(tmp_path):
    pytest.importorskip("onnxruntime")
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from tiny_onnx import build_constant_output_model, yolo_head
    from computer_vision import edge_onnx as eo
    p = tmp_path / "m.onnx"
    p.write_bytes(build_constant_output_model(yolo_head([(320, 320, 100, 100, 0, .9)]), (640, 640),
                                              {"names": "{0: 'pothole', 1: 'a', 2: 'b'}"}))
    det = eo.OnnxDetector(str(p))
    for img in (np.zeros((480, 640), np.uint8), np.zeros((480, 640, 4), np.uint8), np.zeros((50, 50, 1), np.uint8)):
        assert len(det.detect(img)) == 1
    for bad in (np.zeros((0, 0, 3), np.uint8), None, np.zeros((9, 9, 2), np.uint8)):
        with pytest.raises(ValueError):
            det.detect(bad)


# ---------------------------------------------------------------- video upload helper (Windows-safe temp file)
def test_sample_frames_from_bytes_cleans_up(tmp_path):
    import cv2
    import glob
    import tempfile
    path = str(tmp_path / "t.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()
    pattern = os.path.join(tempfile.gettempdir(), "tmp*.mp4")
    before = set(glob.glob(pattern))
    frames = pp.sample_frames_from_bytes(open(path, "rb").read(), "clip.MP4")
    assert len(frames) >= 1 and frames[0].shape == (48, 64, 3)
    with pytest.raises(pp.InvalidInput):
        pp.sample_frames_from_bytes(b"garbage", "x.mp4")
    assert set(glob.glob(pattern)) == before             # no temp files left behind, even after an error
