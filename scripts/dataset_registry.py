"""Manifest-based hazard dataset ingestion with provenance, validation and leakage-safe splitting.

The manifest (CSV or JSON list) is the source of truth. Each row: image, lat, lon, collected_on, source,
annotation_source, verification_status, origin, license, labels (optional). Nothing is invented: an empty
or synthetic-only dataset yields an honest NOT READY report.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone

import config
from evaluation import provenance as prov

VERIFICATION = ("unverified", "single_reviewer", "independent_verified")
REQUIRED = ("image", "lat", "lon", "collected_on", "source", "annotation_source", "verification_status", "origin")
CELL_DEG = 0.01          # ~1.1 km grid cell used to keep neighbouring frames in one split
PHASH_THRESHOLD = 5

# readiness thresholds - deliberately conservative; they gate claims, not ingestion
MIN_REAL_IMAGES = 500
MIN_PER_CLASS = 100
MIN_VERIFIED_FRACTION = 0.5


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float("inf") else None


def load_manifest(path) -> list:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"manifest not found: {path}")
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError("JSON manifest must be a list of objects")
        return data
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _parse_date(v):
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _labels(row):
    raw = row.get("labels")
    if raw in (None, ""):
        return []
    if isinstance(raw, str):
        return [s.strip().lower() for s in raw.replace("|", ";").split(";") if s.strip()]
    return [str(s).strip().lower() for s in raw]


def validate_record(row, root=".", *, now=None) -> list:
    """Return a list of problems for one manifest row (empty list = valid)."""
    now = now or datetime.now(timezone.utc)
    p = []
    for k in REQUIRED:
        if row.get(k) in (None, ""):
            p.append(f"missing {k}")
    if p:
        return p
    lat, lon = _f(row["lat"]), _f(row["lon"])
    if lat is None or lon is None:
        p.append("lat/lon not numeric")
    else:
        la0, lo0, la1, lo1 = config.KARACHI_ADMIN_BBOX
        if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
            p.append("coordinates outside Karachi")
    d = _parse_date(row["collected_on"])
    if d is None:
        p.append("collected_on is not an ISO date")
    elif d > now:
        p.append("collected_on is in the future")
    if str(row["verification_status"]).lower() not in VERIFICATION:
        p.append(f"verification_status must be one of {VERIFICATION}")
    if str(row["origin"]).lower() not in prov.ORIGINS:
        p.append(f"origin must be one of {prov.ORIGINS}")
    path = os.path.join(root, str(row["image"]))
    if not os.path.isfile(path):
        p.append("image file not found")
    return p


def _decode_ok(path) -> bool:
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001 - any decode failure means corrupted
        return False


def _ahash(path, size=8):
    from PIL import Image
    with Image.open(path) as im:
        small = im.convert("L").resize((size, size))
        px = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
    avg = sum(px) / len(px)
    return "".join("1" if v > avg else "0" for v in px)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cell_of(row):
    return (round(float(row["lat"]) / CELL_DEG), round(float(row["lon"]) / CELL_DEG))


def ingest(manifest_path, root=None, *, now=None) -> dict:
    """Validate a manifest and its images. Returns accepted records (with sha256) and rejections with reasons."""
    root = root or os.path.dirname(os.path.abspath(manifest_path))
    rows = load_manifest(manifest_path)
    accepted, rejected, seen_sha, seen_hash = [], [], {}, []
    for i, row in enumerate(rows):
        probs = validate_record(row, root, now=now)
        path = os.path.join(root, str(row.get("image", "")))
        if not probs and not _decode_ok(path):
            probs.append("corrupted or undecodable image")
        sha = ah = None
        if not probs:
            sha = _sha(path)
            if sha in seen_sha:
                probs.append(f"exact duplicate of row {seen_sha[sha]}")
            else:
                ah = _ahash(path)
                for j, h in seen_hash:
                    if sum(a != b for a, b in zip(ah, h)) <= PHASH_THRESHOLD:
                        probs.append(f"near-duplicate of row {j}")
                        break
        if probs:
            rejected.append({"row": i, "image": row.get("image"), "problems": probs})
            continue
        seen_sha[sha] = i
        seen_hash.append((i, ah))
        rec = dict(row)
        rec.update(lat=float(row["lat"]), lon=float(row["lon"]), origin=str(row["origin"]).lower(),
                   verification_status=str(row["verification_status"]).lower(), labels=_labels(row),
                   sha256=sha, row=i)
        accepted.append(rec)
    return {"accepted": accepted, "rejected": rejected,
            "manifest_sha256": _sha(manifest_path), "n_rows": len(rows)}


def split_by_geography(records, ratios=(0.7, 0.15, 0.15), seed=42) -> dict:
    """Assign whole grid cells to one split. Real and non-real records are never placed together:
    only real/cached records receive train/val/test; others go to 'excluded'."""
    from scripts.dataset_tools import geographic_split
    real = [r for r in records if prov.is_real(r)]
    out = {"train": [], "val": [], "test": [], "excluded": [r for r in records if not prov.is_real(r)]}
    if real:
        cells = {}
        for r in real:
            cells.setdefault(cell_of(r), []).append(r)
        pseudo = [{"lat": k[0], "lon": k[1], "_m": v} for k, v in cells.items()]
        sp = geographic_split(pseudo, ratios, seed, cell_degrees=6)  # keys are already integer grid cells
        for name in ("train", "val", "test"):
            out[name] = [m for ps in sp[name] for m in ps["_m"]]
    return out


def leakage_report(splits) -> dict:
    """Cells present in more than one split, and exact image-hash overlaps. Both must be empty."""
    where = {}
    for name in ("train", "val", "test"):
        for r in splits.get(name, []):
            where.setdefault(cell_of(r), set()).add(name)
    shared = {k: sorted(v) for k, v in where.items() if len(v) > 1}
    hashes = {}
    for name in ("train", "val", "test"):
        for r in splits.get(name, []):
            hashes.setdefault(r.get("sha256"), set()).add(name)
    dup = sorted(h for h, v in hashes.items() if h and len(v) > 1)
    return {"leaking_cells": shared, "shared_image_hashes": dup, "clean": not shared and not dup}


def readiness_report(accepted, rejected=(), splits=None) -> dict:
    recs = list(accepted)
    groups = prov.split_by_origin(recs)
    real = groups[prov.REAL] + groups[prov.CACHED]
    per_class = {}
    for r in real:
        for lab in r.get("labels", []):
            per_class[lab] = per_class.get(lab, 0) + 1
    verified = [r for r in real if r["verification_status"] == "independent_verified"]
    vfrac = len(verified) / len(real) if real else 0.0
    splits = splits if splits is not None else split_by_geography(recs)
    leak = leakage_report(splits)
    checks = {
        "enough_real_images": len(real) >= MIN_REAL_IMAGES,
        "classes_covered": bool(per_class) and all(n >= MIN_PER_CLASS for n in per_class.values()),
        "independently_verified": vfrac >= MIN_VERIFIED_FRACTION,
        "no_geographic_leakage": leak["clean"],
        "test_split_nonempty": len(splits["test"]) > 0,
    }
    return {"n_total": len(recs), "n_rejected": len(rejected), "origin_counts": {k: len(v) for k, v in groups.items()},
            "n_real": len(real), "per_class_real": per_class, "verified_fraction": round(vfrac, 3),
            "split_sizes": {k: len(v) for k, v in splits.items()}, "leakage": leak, "checks": checks,
            "ready_for_training": all(checks.values()),
            "thresholds": {"min_real_images": MIN_REAL_IMAGES, "min_per_class": MIN_PER_CLASS,
                           "min_verified_fraction": MIN_VERIFIED_FRACTION},
            "note": "Synthetic and sample records are excluded from every split and from readiness counts."}


PUBLIC_SOURCES = [
    {"name": "OpenStreetMap (Overpass / Geofabrik Pakistan extract)", "use": "road network, drainage and manhole geometry",
     "license": "ODbL", "note": "Attribution and share-alike required."},
    {"name": "Sentinel-2 L2A via Microsoft Planetary Computer STAC", "use": "optical imagery for flood/standing water",
     "license": "free, open (Copernicus)", "note": "Needs network; signed asset URLs."},
    {"name": "Mapillary street-level imagery", "use": "candidate road-surface imagery",
     "license": "CC BY-SA per image", "note": "Requires free API token; verify each image license and label it yourself."},
    {"name": "Public pothole datasets (e.g. RDD2022, Kaggle pothole sets)", "use": "pre-training only",
     "license": "varies - check each", "note": "Not Karachi imagery; must stay origin='sample' or a separate non-Karachi set, never mixed into Karachi evaluation."},
]
