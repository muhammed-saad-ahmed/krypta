"""v6: model registry, dataset registry, satellite diagnostics, calibration, provenance."""
import datetime as dt
import json
import os

import numpy as np
import pytest

from computer_vision import model_registry as mr
from evaluation import calibration as cal
from evaluation import provenance as prov
from geospatial import provider_health as ph
from geospatial import satellite as sat
from scripts import dataset_registry as dr

UTC = dt.timezone.utc


# ------------------------------------------------------------------ provenance
def test_origin_defaults_to_synthetic_when_unknown():
    assert prov.origin_of({}) == prov.SYNTHETIC
    assert prov.origin_of({"is_synthetic": 0}) == prov.REAL
    assert prov.origin_of({"is_synthetic": 1}) == prov.SYNTHETIC
    assert prov.origin_of({"origin": "sample", "is_synthetic": 0}) == prov.SAMPLE


def test_require_real_only_blocks_mixing():
    with pytest.raises(prov.OriginMixError):
        prov.require_real_only([{"origin": "real"}, {"origin": "synthetic"}])
    assert len(prov.require_real_only([{"origin": "real"}, {"origin": "cached"}])) == 2


def test_assert_single_origin_class():
    with pytest.raises(prov.OriginMixError):
        prov.assert_single_origin_class([{"origin": "real"}, {"origin": "sample"}])
    assert prov.assert_single_origin_class([{"origin": "synthetic"}] * 2) == "non-real"


def test_synthetic_rng_reproducible():
    a = [prov.synthetic_rng("demo", 1).random() for _ in range(3)]
    b = [prov.synthetic_rng("demo", 1).random() for _ in range(3)]
    assert a == b and prov.stable_seed("x") != prov.stable_seed("y")


def test_demo_mode_summary():
    s = prov.demo_mode_summary([{"origin": "synthetic"}, {"origin": "real"}])
    assert s["demo_mode"] and not s["all_synthetic"] and s["real_fraction"] == 0.5
    assert prov.demo_mode_summary([])["demo_mode"] is False


# ------------------------------------------------------------------ model registry
@pytest.fixture(autouse=True)
def _no_deep_onnx_check(monkeypatch):
    """The fixtures below are structurally ONNX-like stubs, not real graphs; the optional deep checker (only run when
    `onnx` is installed) would correctly reject them, making results depend on the machine."""
    monkeypatch.setattr(mr, "DEEP_ONNX_CHECK", False)


def test_deep_onnx_check_rejects_fake_graph_when_onnx_installed(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.setattr(mr, "DEEP_ONNX_CHECK", True)
    p = tmp_path / "fake.onnx"
    _write_onnx(p)
    assert mr.inspect_model(str(p)).status == mr.INVALID


def _write_onnx(path, size=4096, head=b"\x08\x07"):
    path.write_bytes(head + b"\x00" * (size - len(head)))


def _card(path, **kw):
    card = {"hazard_category": "road_surface", "classes": ["pothole"], "trained_on": "x", "dataset_version": "v1"}
    card.update(kw)
    with open(mr.card_path(str(path)), "w") as f:
        json.dump(card, f)


def test_no_weights_means_not_trained(tmp_path):
    r = mr.readiness(str(tmp_path))
    assert r["road_surface"]["status"] == mr.NOT_TRAINED and r["drainage"]["status"] == mr.NOT_TRAINED
    assert mr.readiness(str(tmp_path / "missing"))["road_surface"]["model"] is None


def test_tiny_or_bad_weights_invalid(tmp_path):
    p = tmp_path / "m.onnx"
    p.write_bytes(b"\x08")
    assert mr.inspect_model(str(p)).status == mr.INVALID
    _write_onnx(p, head=b"JUNK")
    assert mr.inspect_model(str(p)).status == mr.INVALID
    q = tmp_path / "m.txt"
    q.write_text("x")
    assert mr.inspect_model(str(q)).status == mr.INVALID


def test_weights_without_card_are_undocumented_not_hazard_trained(tmp_path):
    p = tmp_path / "m.onnx"
    _write_onnx(p)
    r = mr.inspect_model(str(p))
    assert r.status == mr.UNDOCUMENTED and r.usable and not r.is_hazard_trained


def test_card_makes_unvalidated_and_eval_makes_validated(tmp_path):
    p = tmp_path / "m.onnx"
    _write_onnx(p)
    _card(p)
    assert mr.inspect_model(str(p)).status == mr.UNVALIDATED
    ev = {"test_set_origin": "real", "n_images": 120, "map_50": 0.4, "geographic_holdout": True}
    _card(p, evaluation=ev)
    r = mr.inspect_model(str(p))
    assert r.status == mr.VALIDATED and r.is_hazard_trained
    _card(p, evaluation=dict(ev, test_set_origin="synthetic"))
    assert mr.inspect_model(str(p)).status == mr.UNVALIDATED
    _card(p, evaluation=dict(ev, geographic_holdout=False))
    assert mr.inspect_model(str(p)).status == mr.UNVALIDATED


def test_card_validation_failures(tmp_path):
    p = tmp_path / "m.onnx"
    _write_onnx(p)
    _card(p, classes=["unicorn"])
    assert mr.inspect_model(str(p)).status == mr.INVALID
    _card(p, hazard_category="nope")
    assert mr.inspect_model(str(p)).status == mr.INVALID
    _card(p, sha256="0" * 64)
    assert mr.inspect_model(str(p)).status == mr.INVALID
    _card(p, sha256=mr.sha256_file(str(p)))
    assert mr.inspect_model(str(p)).status == mr.UNVALIDATED
    open(mr.card_path(str(p)), "w").write("{broken")
    assert mr.inspect_model(str(p)).status == mr.INVALID


def test_readiness_picks_best_per_category(tmp_path):
    a, b = tmp_path / "a.onnx", tmp_path / "b.onnx"
    _write_onnx(a); _write_onnx(b)
    _card(a)
    _card(b, evaluation={"test_set_origin": "real", "n_images": 5, "map_50": 0.1, "geographic_holdout": True})
    r = mr.readiness(str(tmp_path))
    assert r["road_surface"]["status"] == mr.VALIDATED and r["road_surface"]["model"] == "b.onnx"
    assert r["drainage"]["status"] == mr.NOT_TRAINED


def test_confidence_report():
    r = mr.confidence_report([{"confidence": 0.9}, {"confidence": 0.1}], min_conf=0.25)
    assert r["n"] == 2 and r["n_above_threshold"] == 1 and "not calibrated" in r["note"].lower()
    with pytest.raises(ValueError):
        mr.confidence_report([{"confidence": 1.5}])


# ------------------------------------------------------------------ dataset registry
def _img(path, seed, size=64):
    from PIL import Image
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


def _row(name, lat=24.9, lon=67.0, **kw):
    r = {"image": name, "lat": lat, "lon": lon, "collected_on": "2026-01-05", "source": "field",
         "annotation_source": "manual", "verification_status": "independent_verified", "origin": "real",
         "labels": "pothole"}
    r.update(kw)
    return r


def test_validate_record_catches_problems(tmp_path):
    _img(tmp_path / "a.png", 1)
    assert dr.validate_record(_row("a.png"), str(tmp_path)) == []
    assert "coordinates outside Karachi" in dr.validate_record(_row("a.png", lat=31.5, lon=74.3), str(tmp_path))
    assert any("future" in p for p in dr.validate_record(_row("a.png", collected_on="2999-01-01"), str(tmp_path)))
    assert "image file not found" in dr.validate_record(_row("zzz.png"), str(tmp_path))
    assert any("origin" in p for p in dr.validate_record(_row("a.png", origin="fake"), str(tmp_path)))
    assert any("missing source" in p for p in dr.validate_record(_row("a.png", source=""), str(tmp_path)))
    assert any("lat/lon" in p for p in dr.validate_record(_row("a.png", lat="x"), str(tmp_path)))


def test_ingest_rejects_corrupt_and_duplicates(tmp_path):
    _img(tmp_path / "a.png", 1)
    _img(tmp_path / "b.png", 2)
    (tmp_path / "bad.png").write_bytes(b"not an image at all")
    (tmp_path / "a_copy.png").write_bytes((tmp_path / "a.png").read_bytes())
    rows = [_row("a.png"), _row("b.png", lat=24.95), _row("bad.png"), _row("a_copy.png")]
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(rows))
    out = dr.ingest(str(mp))
    assert [r["image"] for r in out["accepted"]] == ["a.png", "b.png"]
    reasons = {r["image"]: r["problems"][0] for r in out["rejected"]}
    assert "corrupted" in reasons["bad.png"] and "duplicate" in reasons["a_copy.png"]
    assert len(out["manifest_sha256"]) == 64 and all(len(r["sha256"]) == 64 for r in out["accepted"])


def test_csv_manifest_and_missing(tmp_path):
    import csv
    _img(tmp_path / "a.png", 1)
    mp = tmp_path / "m.csv"
    with open(mp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(_row("a.png")))
        w.writeheader(); w.writerow(_row("a.png"))
    assert len(dr.ingest(str(mp))["accepted"]) == 1
    with pytest.raises(FileNotFoundError):
        dr.load_manifest(str(tmp_path / "nope.csv"))


def _recs(n, origin="real", verified="independent_verified", lat0=24.8):
    return [{"lat": lat0 + 0.01 * i, "lon": 67.0, "origin": origin, "verification_status": verified,
             "labels": ["pothole"], "sha256": f"h{origin}{i}"} for i in range(n)]


def test_geographic_split_has_no_leakage_and_excludes_synthetic():
    recs = _recs(40) + [dict(r, lat=r["lat"] + 0.0001, sha256=r["sha256"] + "n") for r in _recs(40)]
    syn = _recs(5, origin="synthetic")
    sp = dr.split_by_geography(recs + syn)
    assert dr.leakage_report(sp)["clean"]
    assert len(sp["excluded"]) == 5 and all(r["origin"] == "synthetic" for r in sp["excluded"])
    assert sum(len(sp[k]) for k in ("train", "val", "test")) == 80


def test_leakage_report_detects_problems():
    a = {"lat": 24.9, "lon": 67.0, "sha256": "x"}
    b = {"lat": 24.9, "lon": 67.0, "sha256": "x"}
    rep = dr.leakage_report({"train": [a], "val": [], "test": [b]})
    assert not rep["clean"] and rep["leaking_cells"] and rep["shared_image_hashes"] == ["x"]


def test_readiness_not_ready_for_synthetic_or_small():
    r = dr.readiness_report(_recs(30, origin="synthetic"))
    assert r["n_real"] == 0 and not r["ready_for_training"] and r["origin_counts"]["synthetic"] == 30
    r2 = dr.readiness_report(_recs(30))
    assert not r2["ready_for_training"] and not r2["checks"]["enough_real_images"]
    assert dr.readiness_report([])["ready_for_training"] is False


def test_readiness_ready_when_thresholds_met():
    recs = []
    for i in range(600):
        recs.append({"lat": 24.76 + (i % 60) * 0.006, "lon": 66.9 + (i // 60) * 0.04, "origin": "real",
                     "verification_status": "independent_verified", "labels": ["pothole"], "sha256": f"s{i}"})
    r = dr.readiness_report(recs)
    assert r["ready_for_training"], r["checks"]


def test_public_sources_listed_with_license():
    assert all(s["license"] and s["name"] for s in dr.PUBLIC_SOURCES)


# ------------------------------------------------------------------ satellite diagnostics
class _Resp:
    def __init__(self, obj): self._b = json.dumps(obj).encode()
    def read(self): return self._b
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _opener(responses):
    calls = {"n": 0}
    def op(req, timeout):
        calls["n"] += 1
        r = responses[min(calls["n"] - 1, len(responses) - 1)]
        if isinstance(r, Exception):
            raise r
        return _Resp(r)
    op.calls = calls
    return op


def test_probe_healthy_and_cached():
    ph.clear_health_cache()
    op = _opener([{"stac_version": "1.0.0"}, {"id": "sentinel-2-l2a"}])
    r = ph.probe_stac("https://x/stac", "sentinel-2-l2a", opener=op, retries=0)
    assert r["status"] == ph.HEALTHY and not r["live_data_validated"]
    n = op.calls["n"]
    r2 = ph.probe_stac("https://x/stac", "sentinel-2-l2a", opener=op, retries=0)
    assert r2["cached"] and op.calls["n"] == n


def test_probe_unreachable_retries_and_degraded():
    import urllib.error
    ph.clear_health_cache()
    op = _opener([urllib.error.URLError("down")])
    r = ph.probe_stac("https://y/stac", "c", opener=op, retries=2, backoff=0.0)
    assert r["status"] == ph.UNREACHABLE and r["attempts"] == 3 and "URLError" in r["error"]
    ph.clear_health_cache()
    r = ph.probe_stac("https://z/stac", "c", opener=_opener([{"x": 1}, {"id": "other"}]), retries=0)
    assert r["status"] == ph.DEGRADED and len(r["problems"]) == 2


def test_scene_metadata_validation():
    now = dt.datetime(2026, 6, 1, tzinfo=UTC)
    ok, p = ph.validate_scene_metadata("S2A", now - dt.timedelta(days=2), 10.0, crs="EPSG:32642", size=(100, 100), now=now)
    assert ok and not p
    ok, p = ph.validate_scene_metadata("", now + dt.timedelta(days=1), 150, crs="EPSG:3857", size=(0, 5), now=now)
    assert not ok and len(p) >= 4
    assert not ph.validate_scene_metadata("a", dt.datetime(2010, 1, 1, tzinfo=UTC), 5, now=now)[0]
    assert not ph.validate_scene_metadata("a", now, None, now=now)[0]
    assert not ph.validate_scene_metadata("a", now, 90, now=now)[0]
    assert not ph.validate_scene_metadata("a", now, 5, crs="garbage", now=now)[0]


def _bundle(n=16, scl=4):
    rng = np.random.default_rng(0)
    b = {k: (0.1 + 0.05 * rng.random((n, n))).astype(np.float32) for k in ph.BANDS}
    b["scl"] = np.full((n, n), scl, np.uint8)
    return b


def test_raster_bundle_validation():
    assert ph.validate_raster_bundle(_bundle(), 16)["ok"]
    b = _bundle(); del b["nir"]
    assert not ph.validate_raster_bundle(b, 16)["ok"]
    assert not ph.validate_raster_bundle(_bundle(8), 16)["ok"]
    b = _bundle(); b["red"][0, 0] = np.inf
    assert not ph.validate_raster_bundle(b, 16)["ok"]
    b = _bundle(); b["green"] = b["green"] * 100
    assert any("reflectance" in x for x in ph.validate_raster_bundle(b, 16)["problems"])
    b = _bundle(); b["swir"] = np.full((16, 16), 0.2, np.float32)
    assert any("constant" in x for x in ph.validate_raster_bundle(b, 16)["problems"])
    r = ph.validate_raster_bundle(_bundle(scl=9), 16)
    assert not r["ok"] and r["cloud_fraction"] == 1.0
    b = _bundle(); b["green"][:3] = np.nan
    assert ph.validate_raster_bundle(b, 16)["ok"]      # NaN = nodata is legitimate


def test_classify_observation_only_live_when_validated():
    assert ph.classify_observation(provider_is_synthetic=True, metadata_ok=True, raster_ok=True) == ph.SYNTHETIC
    assert ph.classify_observation(provider_is_synthetic=False, metadata_ok=True, raster_ok=False) == ph.INVALID
    assert ph.classify_observation(provider_is_synthetic=False, metadata_ok=False, raster_ok=True) == ph.INVALID
    assert ph.classify_observation(provider_is_synthetic=False, metadata_ok=True, raster_ok=True) == ph.LIVE
    assert ph.classify_observation(provider_is_synthetic=False, metadata_ok=True, raster_ok=True, from_cache=True) == ph.CACHED
    assert all(ph.label_text(k) for k in (ph.LIVE, ph.CACHED, ph.SYNTHETIC, ph.INVALID))


def test_spectral_indices_against_hand_computed_values():
    g, r, n, s = np.array([0.1]), np.array([0.2]), np.array([0.4]), np.array([0.05])
    assert sat.ndwi(g, n)[0] == pytest.approx((0.1 - 0.4) / (0.1 + 0.4))
    assert sat.mndwi(g, s)[0] == pytest.approx((0.1 - 0.05) / (0.1 + 0.05))
    assert sat.ndvi(n, r)[0] == pytest.approx((0.4 - 0.2) / (0.4 + 0.2))
    water = sat.ndwi(np.array([0.08]), np.array([0.02]))[0]
    veg = sat.ndvi(np.array([0.5]), np.array([0.05]))[0]
    assert water > 0.3 and veg > 0.6
    assert np.isnan(sat.ndwi(np.array([0.0]), np.array([0.0]))[0]) or sat.ndwi(np.array([0.0]), np.array([0.0]))[0] == 0


def test_synthetic_provider_is_never_classified_live():
    p = sat.SyntheticSatelliteProvider()
    assert p.is_synthetic
    assert ph.classify_observation(provider_is_synthetic=p.is_synthetic, metadata_ok=True, raster_ok=True) == ph.SYNTHETIC


# ------------------------------------------------------------------ calibration
def test_brier_and_logloss_known_values():
    assert cal.brier_score([1, 0], [1, 0]) == 0.0
    assert cal.brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert cal.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert cal.brier_skill([0.5] * 4, [1, 0, 1, 0]) == pytest.approx(0.0)


def test_input_validation():
    for bad in (([1.2], [1]), ([0.5], [2]), ([0.5, 0.5], [1]), ([], []), ([float("nan")], [1])):
        with pytest.raises(ValueError):
            cal.brier_score(*bad)


def test_reliability_bins_and_ece():
    p = [0.1] * 10 + [0.9] * 10
    y = [0] * 9 + [1] + [1] * 9 + [0]
    bins = cal.reliability_bins(p, y, 10)
    assert sum(b["n"] for b in bins) == 20
    ece, mce = cal.ece_mce(p, y)
    assert ece == pytest.approx(0.0) and mce == pytest.approx(0.0)
    ece2, _ = cal.ece_mce([0.9] * 10, [0] * 10)
    assert ece2 == pytest.approx(0.9)
    assert cal.reliability_bins([1.0], [1], 10)[9]["n"] == 1


def test_wilson_interval():
    lo, hi = cal.wilson_interval(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert cal.wilson_interval(0, 0) == (0.0, 1.0)


def test_pav_is_monotone():
    kx, kv = cal._pav([0.1, 0.2, 0.3, 0.4], [1, 0, 1, 0])
    assert all(a <= b for a, b in zip(kv, kv[1:]))


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    return p, (rng.random(n) < p).astype(int)


def test_not_calibrated_without_independent_labels():
    p, y = _data(400)
    r = cal.evaluate_calibration(p, y)
    assert r.status == cal.UNCALIBRATED and "independently verified" in r.statement


def test_not_calibrated_for_small_sample():
    p, y = _data(50)
    r = cal.evaluate_calibration(p, y, labels_independent=True)
    assert r.status == cal.UNCALIBRATED and not r.gate["passed"]


def test_synthetic_outcomes_are_descriptive_only():
    p, y = _data(400)
    r = cal.evaluate_calibration(p, y, origins=[{"origin": "synthetic"}] * 400, labels_independent=True)
    assert r.status == cal.DESCRIPTIVE and "synthetic" in r.statement


def test_mixed_origins_refused():
    p, y = _data(400)
    with pytest.raises(prov.OriginMixError):
        cal.evaluate_calibration(p, y, origins=[{"origin": "real"}] * 200 + [{"origin": "synthetic"}] * 200)


def test_calibrated_only_with_real_independent_enough_well_fit_data():
    p, y = _data(500, seed=3)
    r = cal.evaluate_calibration(p, y, origins=[{"origin": "real"}] * 500, labels_independent=True)
    assert r.status == cal.CALIBRATED and r.brier_ci[0] <= r.brier <= r.brier_ci[1]
    r2 = cal.evaluate_calibration(1 - p, y, origins=[{"origin": "real"}] * 500, labels_independent=True)
    assert r2.status == cal.UNCALIBRATED and "miscalibrated" in r2.statement


def test_fit_isotonic_refuses_insufficient_or_synthetic():
    p, y = _data(50)
    with pytest.raises(cal.InsufficientDataError):
        cal.fit_isotonic(p, y)
    p, y = _data(400)
    with pytest.raises(prov.OriginMixError):
        cal.fit_isotonic(p, y, origins=[{"origin": "synthetic"}] * 400)
    c = cal.fit_isotonic(p, y, origins=[{"origin": "real"}] * 400)
    assert 0.0 <= c(0.0) <= c(0.5) <= c(1.0) <= 1.0


def _assessment(**kw):
    a = {"evidence_confidence": 0.7, "flags": [], "n_independent_sources": 3, "cv_strength": 0.5,
         "osint_strength": 0.6, "satellite_strength": 0.0, "is_synthetic": False, "explanation": "why"}
    a.update(kw)
    return a


def test_describe_assessment_withholds_probability_without_calibrator():
    d = cal.describe_assessment(_assessment(), None, [0.8, 0.6])
    assert d["calibrated_probability"] is None and d["detector_confidence"]["calibrated"] is False
    assert d["missing_modalities"] == ["satellite"] and d["detector_confidence"]["max"] == 0.8
    assert "ordinal" in d["calibration_note"]


def test_describe_assessment_flags_quality_and_never_calibrates_synthetic():
    p, y = _data(400)
    c = cal.fit_isotonic(p, y, origins=[{"origin": "real"}] * 400)
    a = _assessment(flags=["satellite_contradiction", "single_modality", "synthetic_data_included"],
                    is_synthetic=True, n_independent_sources=1)
    d = cal.describe_assessment(a, c)
    assert d["calibrated_probability"] is None and d["support_level"] == "low"
    assert len(d["quality_issues"]) == 3
    assert cal.describe_assessment(_assessment(), c)["calibrated_probability"] is not None


# ------------------------------------------------------------------ live-provider validation gate
def _live_wrapper(corrupt):
    inner = sat.SyntheticSatelliteProvider()

    class Live(sat.SceneProvider):
        name, is_synthetic = "fake-live", False
        def search(self, *a, **k): return inner.search(*a, **k)
        def read(self, scene, bbox, size):
            out = dict(inner.read(scene, bbox, size))
            if corrupt == "range":
                out["green"] = np.asarray(out["green"]) * 1000
            elif corrupt == "missing":
                out.pop("nir")
            return out
    return Live()


@pytest.mark.parametrize("corrupt", ["range", "missing"])
def test_invalid_live_data_is_never_reported_as_observation(tmp_path, corrupt):
    from database import db as kpdb
    conn = kpdb.connect(str(tmp_path / "t.db"))
    ev = sat.SatelliteVerifier(conn, _live_wrapper(corrupt)).verify(24.9215, 67.0925, "waterlogging")
    assert ev.verdict == sat.INCONCLUSIVE and not ev.is_synthetic
    assert any("invalid" in n for n in ev.notes)


def test_valid_live_shaped_data_passes_gate(tmp_path):
    from database import db as kpdb
    conn = kpdb.connect(str(tmp_path / "t2.db"))
    ev = sat.SatelliteVerifier(conn, _live_wrapper(None)).verify(24.9215, 67.0925, "waterlogging")
    assert ev.verdict != sat.INCONCLUSIVE or not any("invalid" in n for n in ev.notes)


def test_readiness_panel_wired_into_model_lab_and_compiles():
    import py_compile
    src = open("app.py", encoding="utf-8").read()
    assert "from app_ui.readiness import render_readiness" in src and "render_readiness()" in src
    py_compile.compile("app_ui/readiness.py", doraise=True)
