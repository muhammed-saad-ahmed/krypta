"""Satellite provider diagnostics and data-quality gates.

Nothing here reports a live observation unless a provider actually returned data that passes validation.
All checks are pure functions over metadata/arrays, so they are testable offline; only `probe_stac` touches the
network (stdlib urllib, bounded timeout, bounded retries).
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np

import config

UTC = dt.timezone.utc
SENTINEL2_FIRST_ACQUISITION = dt.datetime(2015, 6, 23, tzinfo=UTC)   # Sentinel-2A operational start
REFLECTANCE_RANGE = (-0.2, 1.5)      # L2A reflectance after scale/offset; outside this is a decoding error
BANDS = ("green", "red", "nir", "swir")

HEALTHY, DEGRADED, UNREACHABLE = "HEALTHY", "DEGRADED", "UNREACHABLE"
LIVE, CACHED, SYNTHETIC, INVALID = "LIVE_OBSERVATION", "CACHED_OBSERVATION", "SYNTHETIC", "INVALID_DATA"

class InvalidProviderData(ValueError):
    """A provider returned scenes/arrays that fail validation; they must not be reported as observations."""


_health_cache: dict = {}
_lock = threading.Lock()


def probe_stac(url=None, collection=None, *, timeout=8.0, retries=2, backoff=0.5, ttl=60.0, opener=None, now=None):
    """Probe the STAC root and collection. Returns a diagnostics dict; never raises.
    `opener(request, timeout)` is injectable for tests; results are cached for `ttl` seconds."""
    url = (url or config.SAT_STAC_URL).rstrip("/")
    collection = collection or config.SAT_COLLECTION
    key = (url, collection)
    clock = now or time.monotonic
    with _lock:
        hit = _health_cache.get(key)
        if hit and clock() - hit[0] < ttl:
            return dict(hit[1], cached=True)
    opener = opener or (lambda req, timeout: urllib.request.urlopen(req, timeout=timeout))
    attempts, error, root, col, latency = 0, None, None, None, None
    for i in range(max(1, retries + 1)):
        attempts += 1
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "KryptaResearchBot"})
            with opener(req, timeout) as r:
                root = json.loads(r.read().decode("utf-8"))
            req2 = urllib.request.Request(f"{url}/collections/{collection}", headers={"Accept": "application/json"})
            with opener(req2, timeout) as r:
                col = json.loads(r.read().decode("utf-8"))
            latency = time.monotonic() - t0
            error = None
            break
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
            error = f"{type(e).__name__}: {e}"
            if i < retries:
                time.sleep(backoff * (2 ** i))
    problems = []
    if error is None:
        if not isinstance(root, dict) or "stac_version" not in root:
            problems.append("root document has no stac_version")
        if not isinstance(col, dict) or col.get("id") != collection:
            problems.append(f"collection {collection!r} not served")
    status = UNREACHABLE if error else (DEGRADED if problems else HEALTHY)
    out = {"status": status, "url": url, "collection": collection, "attempts": attempts,
           "latency_s": round(latency, 3) if latency is not None else None, "error": error, "problems": problems,
           "stac_version": (root or {}).get("stac_version") if isinstance(root, dict) else None,
           "cached": False, "live_data_validated": False}
    out["note"] = ("Connectivity only. This does not validate imagery content; live data is validated per scene."
                   if status == HEALTHY else "Provider not usable; the app will fall back to the synthetic layer and say so.")
    with _lock:
        _health_cache[key] = (clock(), out)
    return out


def clear_health_cache():
    with _lock:
        _health_cache.clear()


def validate_scene_metadata(scene_id, acquired, cloud_cover, *, crs=None, size=None, now=None, max_cloud=None):
    """Validate STAC-level metadata. Returns (ok, problems)."""
    now = now or dt.datetime.now(UTC)
    max_cloud = config.SAT_MAX_CLOUD_PCT if max_cloud is None else max_cloud
    p = []
    if not scene_id:
        p.append("missing scene id")
    if not isinstance(acquired, dt.datetime):
        p.append("acquisition time missing")
    else:
        t = acquired if acquired.tzinfo else acquired.replace(tzinfo=UTC)
        if t > now:
            p.append("acquisition date is in the future")
        if t < SENTINEL2_FIRST_ACQUISITION:
            p.append("acquisition predates Sentinel-2")
    if cloud_cover is None:
        p.append("cloud cover unknown")
    elif not (0.0 <= float(cloud_cover) <= 100.0):
        p.append("cloud cover outside 0-100")
    elif float(cloud_cover) > max_cloud:
        p.append(f"cloud cover {float(cloud_cover):.0f}% exceeds {max_cloud:.0f}%")
    if crs is not None:
        s = str(crs).upper()
        if not (s.startswith("EPSG:") and s[5:].isdigit()):
            p.append(f"unrecognised CRS {crs!r}")
        elif s[5:] not in {"4326"} and not (s[5:].startswith(("326", "327")) and len(s[5:]) == 5):
            p.append(f"CRS {crs} is neither WGS84 nor a UTM zone")
    if size is not None and (len(size) != 2 or min(size) <= 0):
        p.append(f"invalid raster dimensions {size}")
    return (not p), p


def validate_raster_bundle(bundle, size_px, *, min_valid_fraction=0.5):
    """Validate the arrays returned by a provider.read(). Returns a quality dict with ok/problems."""
    p = []
    shapes = {}
    for b in BANDS + ("scl",):
        a = bundle.get(b) if hasattr(bundle, "get") else None
        if a is None:
            p.append(f"band {b} missing")
            continue
        a = np.asarray(a)
        shapes[b] = a.shape
        if a.shape != (size_px, size_px):
            p.append(f"band {b} shape {a.shape} != {(size_px, size_px)}")
        if b != "scl":
            if np.isinf(a).any():
                p.append(f"band {b} contains infinite values")
            f = a[np.isfinite(a)]       # NaN marks nodata by design (dn_to_reflectance)
            if f.size == 0:
                p.append(f"band {b} has no finite pixels")
            if f.size and (f.min() < REFLECTANCE_RANGE[0] or f.max() > REFLECTANCE_RANGE[1]):
                p.append(f"band {b} reflectance outside {REFLECTANCE_RANGE} (bad scale/offset?)")
            if f.size and float(f.max()) == float(f.min()):
                p.append(f"band {b} is constant (empty read?)")
    out = {"ok": False, "problems": p, "valid_fraction": None, "cloud_fraction": None, "shapes": shapes}
    if p:
        return out
    scl = np.asarray(bundle["scl"])
    from geospatial.satellite import valid_mask_from_scl
    valid = valid_mask_from_scl(scl)
    cloud = np.isin(scl, (3, 8, 9, 10))
    out["valid_fraction"] = float(valid.mean())
    out["cloud_fraction"] = float(cloud.mean())
    if out["valid_fraction"] < min_valid_fraction:
        p.append(f"only {out['valid_fraction']:.0%} of pixels are valid (cloud/shadow/nodata)")
    out["ok"] = not p
    return out


def classify_observation(*, provider_is_synthetic, metadata_ok, raster_ok, from_cache=False):
    """The only place a result may be called a live observation."""
    if provider_is_synthetic:
        return SYNTHETIC
    if not (metadata_ok and raster_ok):
        return INVALID
    return CACHED if from_cache else LIVE


def label_text(kind):
    return {LIVE: "Live Sentinel-2 observation (validated)", CACHED: "Cached Sentinel-2 observation (validated)",
            SYNTHETIC: "Synthetic simulated scene - not a real observation",
            INVALID: "Provider returned data that failed validation - not used"}[kind]
