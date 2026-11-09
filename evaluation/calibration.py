"""Calibration of fusion evidence strength against independently verified real-world outcomes.

Evidence strength E (fusion output), raw detector confidence, and a calibrated probability are three different
quantities. E is only ever mapped to a probability by a calibrator fitted on REAL, independently labelled
outcomes that pass the sample-size gate below. Without that, `calibrated_probability` is None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from evaluation import provenance as prov

# Gate for any claim of calibration. Conservative and explicit; change only with justification.
MIN_LABELLED = 200
MIN_POSITIVES = 30
MIN_NEGATIVES = 30
MAX_ECE_FOR_CALIBRATED = 0.10

UNCALIBRATED = "UNCALIBRATED"
CALIBRATED = "CALIBRATED"
DESCRIPTIVE = "DESCRIPTIVE_ONLY"


def _arrays(p, y):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("predictions and outcomes must be 1-D arrays of equal length")
    if p.size == 0:
        raise ValueError("no samples")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("predicted probabilities must be finite and within [0, 1]")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("outcomes must be binary (0/1)")
    return p, y


def brier_score(p, y):
    p, y = _arrays(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y, eps=1e-12):
    p, y = _arrays(p, y)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_skill(p, y):
    """1 - Brier / Brier(base rate). <= 0 means no better than always predicting the base rate."""
    p, y = _arrays(p, y)
    ref = float(np.mean((y.mean() - y) ** 2))
    return None if ref == 0.0 else float(1.0 - brier_score(p, y) / ref)


def reliability_bins(p, y, n_bins=10):
    """Equal-width bins. Each: lower, upper, n, mean_pred, observed_rate (None if empty)."""
    p, y = _arrays(p, y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        out.append({"lower": float(edges[b]), "upper": float(edges[b + 1]), "n": n,
                    "mean_pred": float(p[m].mean()) if n else None,
                    "observed_rate": float(y[m].mean()) if n else None})
    return out


def ece_mce(p, y, n_bins=10):
    bins = reliability_bins(p, y, n_bins)
    n = sum(b["n"] for b in bins)
    gaps = [(b["n"], abs(b["mean_pred"] - b["observed_rate"])) for b in bins if b["n"]]
    return (float(sum(k * g for k, g in gaps) / n), float(max(g for _, g in gaps)))


def wilson_interval(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def bootstrap_ci(p, y, fn=brier_score, n_boot=500, seed=0, alpha=0.05):
    p, y = _arrays(p, y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, p.size, p.size)
        vals.append(fn(p[i], y[i]))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def sample_size_gate(y):
    y = np.asarray(y, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    missing = []
    if y.size < MIN_LABELLED:
        missing.append(f"{y.size}/{MIN_LABELLED} labelled outcomes")
    if pos < MIN_POSITIVES:
        missing.append(f"{pos}/{MIN_POSITIVES} verified positives")
    if neg < MIN_NEGATIVES:
        missing.append(f"{neg}/{MIN_NEGATIVES} verified negatives")
    return {"passed": not missing, "n": int(y.size), "positives": pos, "negatives": neg, "missing": missing}


def _pav(x, y):
    """Pool-adjacent-violators isotonic regression; returns (knots_x, fitted_y)."""
    order = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]
    vals, wts, xr = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi); wts.append(1.0); xr.append([xi])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            xr[-2] += xr[-1]
            vals[-2], wts[-2] = v, w
            vals.pop(); wts.pop(); xr.pop()
    kx = [float(np.mean(g)) for g in xr]
    return np.array(kx), np.array(vals)


@dataclass
class IsotonicCalibrator:
    knots: np.ndarray
    values: np.ndarray
    n_fit: int
    fitted_on: str = "real"

    def __call__(self, e):
        return float(np.clip(np.interp(float(e), self.knots, self.values), 0.0, 1.0))


def fit_isotonic(evidence, outcomes, *, origins=None):
    """Fit E -> P(hazard confirmed). Refuses non-real data and sets that fail the sample-size gate."""
    e, y = _arrays(evidence, outcomes)
    if origins is not None:
        prov.require_real_only(origins, what="calibration fitting")
    gate = sample_size_gate(y)
    if not gate["passed"]:
        raise InsufficientDataError("; ".join(gate["missing"]))
    kx, kv = _pav(e, y)
    return IsotonicCalibrator(kx, kv, int(y.size))


class InsufficientDataError(ValueError):
    pass


@dataclass
class CalibrationReport:
    status: str
    n: int
    base_rate: float | None
    brier: float | None = None
    brier_ci: tuple | None = None
    brier_skill: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    mce: float | None = None
    bins: list = field(default_factory=list)
    gate: dict = field(default_factory=dict)
    statement: str = ""


def evaluate_calibration(probs, outcomes, *, origins=None, labels_independent=False, n_bins=10, seed=0):
    """Score probabilities against outcomes. Status is CALIBRATED only if: all records real, labels independently
    verified, sample-size gate passed and ECE within tolerance. Otherwise the numbers are descriptive only."""
    p, y = _arrays(probs, outcomes)
    if origins is not None:
        prov.assert_single_origin_class(origins, what="calibration evaluation")
    gate = sample_size_gate(y)
    real = True if origins is None else prov.is_real(origins[0]) if len(origins) else False
    rep = CalibrationReport(status=UNCALIBRATED, n=int(p.size), base_rate=float(y.mean()), gate=gate)
    rep.brier, rep.brier_skill, rep.log_loss = brier_score(p, y), brier_skill(p, y), log_loss(p, y)
    rep.brier_ci = bootstrap_ci(p, y, seed=seed) if p.size >= 2 else None
    rep.ece, rep.mce = ece_mce(p, y, n_bins)
    rep.bins = reliability_bins(p, y, n_bins)
    reasons = []
    if not real:
        reasons.append("records are synthetic/sample, not real outcomes")
    if not labels_independent:
        reasons.append("labels are not independently verified")
    reasons += gate["missing"]
    if reasons:
        rep.status = DESCRIPTIVE if not real else UNCALIBRATED
        rep.statement = ("Not calibrated: " + "; ".join(reasons) + ". Metrics are descriptive and must not be quoted "
                         "as real-world reliability.")
    elif rep.ece > MAX_ECE_FOR_CALIBRATED:
        rep.statement = f"Evaluated on sufficient real data but ECE {rep.ece:.3f} exceeds {MAX_ECE_FOR_CALIBRATED}: miscalibrated."
    else:
        rep.status = CALIBRATED
        rep.statement = f"Calibrated on {rep.n} independently verified real outcomes (ECE {rep.ece:.3f})."
    return rep


def describe_assessment(assessment, calibrator=None, detector_confidences=None) -> dict:
    """Separate the three quantities and say why. `assessment` is a fusion.score_cell() dict."""
    flags = list(assessment.get("flags", []))
    n_src = int(assessment.get("n_independent_sources", 0))
    quality = []
    if "satellite_contradiction" in flags:
        quality.append("contradictory evidence: clear satellite imagery shows no change")
    if "single_modality" in flags:
        quality.append("only one evidence modality")
    for f, msg in (("synthetic_data_included", "includes SYNTHETIC data"), ("cv_model_unvalidated", "CV model unvalidated"),
                   ("stale_evidence", "evidence older than 7 days"),
                   ("satellite_inconclusive", "satellite check inconclusive"),
                   ("satellite_not_checked", "satellite not checked")):
        if f in flags:
            quality.append(msg)
    missing = [m for m in ("cv", "osint", "satellite") if float(assessment.get(f"{m}_strength", 0) or 0) == 0.0]
    dc = [float(c) for c in (detector_confidences or [])]
    cal_p = None
    note = "No validated calibrator: evidence strength is an ordinal score, not a probability."
    if calibrator is not None and not assessment.get("is_synthetic") and calibrator.fitted_on == "real":
        cal_p = calibrator(assessment["evidence_confidence"])
        note = f"Calibrated probability from an isotonic map fitted on {calibrator.n_fit} real labelled outcomes."
    level = "low" if (n_src <= 1 or len(quality) >= 3) else ("moderate" if len(quality) >= 1 else "higher")
    return {"evidence_strength": assessment.get("evidence_confidence"),
            "detector_confidence": {"values": dc, "max": max(dc) if dc else None, "calibrated": False},
            "calibrated_probability": cal_p, "calibration_note": note,
            "quality_issues": quality, "missing_modalities": missing, "independent_sources": n_src,
            "support_level": level, "why": assessment.get("explanation", "")}
