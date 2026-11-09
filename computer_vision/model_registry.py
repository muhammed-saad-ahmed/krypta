"""Hazard-model registry: separates the COCO baseline from custom-trained hazard models and validates weights.

A model is only ever reported as TRAINED when real weights exist AND a sidecar card (<weights>.card.json)
documents what it was trained on. Nothing here trains, simulates or fabricates a model or its metrics.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import config

# status values
NOT_TRAINED = "NOT_TRAINED"        # no weights present
INVALID = "INVALID_WEIGHTS"        # file present but fails validation
UNDOCUMENTED = "UNDOCUMENTED"      # valid weights, no model card -> cannot be called hazard-trained
UNVALIDATED = "UNVALIDATED"        # valid weights + card, no evaluation on real held-out data
VALIDATED = "VALIDATED"            # card carries an evaluation on a real, geographically held-out test set
BASELINE = "BASELINE_ONLY"

SUPPORTED_SUFFIXES = (".onnx", ".pt")
ONNX_MIN_BYTES = 1024
DEEP_ONNX_CHECK = True   # run onnx.checker when the optional `onnx` package is installed
_CARD_REQUIRED = ("hazard_category", "classes", "trained_on", "dataset_version")


@dataclass(frozen=True)
class HazardSpec:
    category: str
    classes: tuple
    description: str = ""


# Modular hazard categories. Adding a category is one entry; nothing else changes.
HAZARD_SPECS = {
    "road_surface": HazardSpec("road_surface", ("pothole",), "Road-surface damage"),
    "drainage": HazardSpec("drainage", ("open_manhole", "sewage_overflow"), "Drainage / sewerage hazards"),
}


@dataclass
class ModelReport:
    path: str
    format: str
    status: str
    sha256: str = ""
    size_bytes: int = 0
    classes: list = field(default_factory=list)
    hazard_category: str = ""
    problems: list = field(default_factory=list)
    card: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)

    @property
    def usable(self):
        return self.status in (UNDOCUMENTED, UNVALIDATED, VALIDATED)

    @property
    def is_hazard_trained(self):
        return self.status in (UNVALIDATED, VALIDATED)

    def limitation(self):
        return {
            NOT_TRAINED: "No custom hazard weights present. Only the general-purpose COCO baseline is available.",
            INVALID: "Weights failed validation: " + "; ".join(self.problems),
            UNDOCUMENTED: "Weights load but have no model card, so what they were trained on is unknown.",
            UNVALIDATED: "Hazard-trained per its card, but not evaluated on a real held-out Karachi test set. "
                         "Do not quote accuracy.",
            VALIDATED: "Evaluated on a real held-out test set recorded in the model card.",
            BASELINE: "General-purpose baseline; has no hazard classes.",
        }[self.status]


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def card_path(weights_path) -> str:
    return os.path.splitext(weights_path)[0] + ".card.json"


def _validate_container(path, fmt, problems):
    size = os.path.getsize(path)
    if size < ONNX_MIN_BYTES:
        problems.append(f"file is only {size} bytes (too small to be a real model)")
        return
    with open(path, "rb") as f:
        head = f.read(8)
    if fmt == ".pt":
        # torch >=1.6 checkpoints are zip archives; legacy ones start with a pickle protocol byte
        if not (head.startswith(b"PK") or head[:1] == b"\x80"):
            problems.append("not a PyTorch checkpoint (bad header)")
    else:
        # ONNX is a protobuf ModelProto; field 1 (ir_version) tag is 0x08
        if head[:1] != b"\x08":
            problems.append("not an ONNX protobuf (bad header)")
        if not DEEP_ONNX_CHECK:
            return
        try:
            import onnx  # optional; deep check only when installed
            onnx.checker.check_model(onnx.load(path))
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001 - surface the checker's message
            problems.append(f"onnx checker: {str(e)[:160]}")


def _load_card(path, problems):
    cp = card_path(path)
    if not os.path.exists(cp):
        return {}
    try:
        with open(cp, encoding="utf-8") as f:
            card = json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f"model card unreadable: {e}")
        return {}
    if not isinstance(card, dict):
        problems.append("model card must be a JSON object")
        return {}
    missing = [k for k in _CARD_REQUIRED if not card.get(k)]
    if missing:
        problems.append(f"model card missing fields: {', '.join(missing)}")
        return {}
    return card


def _evaluation_ok(card, problems):
    ev = card.get("evaluation")
    if not ev:
        return False
    need = ("test_set_origin", "n_images", "map_50")
    if any(k not in ev for k in need):
        problems.append("evaluation block incomplete")
        return False
    if str(ev["test_set_origin"]).lower() != "real":
        problems.append("evaluation test set is not marked real; ignored")
        return False
    if not ev.get("geographic_holdout"):
        problems.append("evaluation lacks geographic hold-out; ignored")
        return False
    return int(ev["n_images"]) > 0


def inspect_model(path) -> ModelReport:
    fmt = os.path.splitext(path)[1].lower()
    if fmt not in SUPPORTED_SUFFIXES:
        return ModelReport(path, fmt, INVALID, problems=[f"unsupported format {fmt or '(none)'}"])
    if not os.path.isfile(path):
        return ModelReport(path, fmt, NOT_TRAINED, problems=["file not found"])
    problems: list = []
    rep = ModelReport(path, fmt, INVALID, size_bytes=os.path.getsize(path))
    _validate_container(path, fmt, problems)
    if problems:
        rep.problems = problems
        return rep
    rep.sha256 = sha256_file(path)
    card = _load_card(path, problems)
    rep.card = card
    if card:
        rep.hazard_category = str(card["hazard_category"])
        rep.classes = list(card["classes"])
        spec = HAZARD_SPECS.get(rep.hazard_category)
        if spec is None:
            problems.append(f"unknown hazard_category {rep.hazard_category!r}")
        else:
            extra = [c for c in rep.classes if c not in spec.classes]
            if extra:
                problems.append(f"classes {extra} not defined for {rep.hazard_category}")
        declared = card.get("sha256")
        if declared and declared != rep.sha256:
            problems.append("sha256 in card does not match the weights file")
    if any(p.startswith(("onnx checker", "classes", "sha256", "unknown", "model card")) for p in problems):
        rep.problems = problems
        rep.status = INVALID
        return rep
    rep.problems = problems
    if not card:
        rep.status = UNDOCUMENTED
    elif _evaluation_ok(card, problems):
        rep.status, rep.evaluation = VALIDATED, card["evaluation"]
    else:
        rep.status = UNVALIDATED
    return rep


def scan_models(directory=None) -> list:
    d = directory or config.EDGE_MODEL_DIR
    if not os.path.isdir(d):
        return []
    return [inspect_model(os.path.join(d, n)) for n in sorted(os.listdir(d))
            if os.path.splitext(n)[1].lower() in SUPPORTED_SUFFIXES]


def readiness(directory=None) -> dict:
    """Per-hazard-category availability. Categories with no valid weights report NOT_TRAINED."""
    reports = scan_models(directory)
    out = {}
    for cat, spec in HAZARD_SPECS.items():
        mine = [r for r in reports if r.hazard_category == cat]
        best = None
        for r in mine:
            rank = {VALIDATED: 3, UNVALIDATED: 2, UNDOCUMENTED: 1}.get(r.status, 0)
            if best is None or rank > best[0]:
                best = (rank, r)
        if best and best[0] > 0:
            r = best[1]
            out[cat] = {"status": r.status, "model": os.path.basename(r.path), "classes": r.classes,
                        "limitation": r.limitation()}
        else:
            out[cat] = {"status": NOT_TRAINED, "model": None, "classes": list(spec.classes),
                        "limitation": ModelReport("", "", NOT_TRAINED).limitation()}
    out["_unassigned"] = [{"model": os.path.basename(r.path), "status": r.status, "limitation": r.limitation()}
                          for r in reports if r.hazard_category not in HAZARD_SPECS]
    return out


def confidence_report(detections, *, min_conf=0.25) -> dict:
    """Summarise detector output confidences. These are raw model scores, NOT calibrated probabilities."""
    confs = [float(d["confidence"]) for d in detections if "confidence" in d]
    bad = [c for c in confs if not (0.0 <= c <= 1.0) or c != c]
    if bad:
        raise ValueError(f"{len(bad)} detection confidence(s) outside [0,1]")
    kept = [c for c in confs if c >= min_conf]
    return {"n": len(confs), "n_above_threshold": len(kept), "min_conf": min_conf,
            "mean": sum(kept) / len(kept) if kept else None, "max": max(confs) if confs else None,
            "note": "Raw detector scores, not calibrated probabilities."}
