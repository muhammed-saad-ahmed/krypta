<p align="center">
  <img src="docs/krypta-banner.png" alt="KRYPTA - Karachi Risk & YOLO-driven Platform for Terrain Analysis" width="100%">
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-2.4.0-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Python" src="https://img.shields.io/badge/built%20with-Python%20%2B%20Streamlit-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Cost" src="https://img.shields.io/badge/cost-%240%20free%20tools-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-F5A524?style=flat-square&labelColor=0C111A">
  <a href="https://github.com/muhammed-saad-ahmed/krypta/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/muhammed-saad-ahmed/krypta/actions/workflows/tests.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#what-the-system-does">Features</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#quick-start-the-multi-modal-demo-offline-0-no-network">Quick start</a> &nbsp;·&nbsp;
  <a href="#project-structure">Structure</a> &nbsp;·&nbsp;
  <a href="#honesty-statement">Honesty</a>
</p>

# KRYPTA
### Karachi Risk & YOLO-driven Platform for Terrain Analysis

> **An independent research prototype exploring low-cost, auditable AI infrastructure-risk intelligence for Karachi.**
>
> *Not an official municipal system, safety rating, government service, or production-ready hazard detection system.*

**Author:** Muhammad Saad Ahmed ([LinkedIn](https://www.linkedin.com/in/muhammed-saad-ahmed) · [GitHub](https://github.com/muhammed-saad-ahmed))  
**Version:** 2.4.0 (multi-modal edition, demo-ready)
**License:** MIT

---

## In 30 seconds

**What is it?** A research prototype that tries to spot dangerous road/sewage problems in Karachi (open manholes, potholes, flooding) by combining three cheap sources: photos, public community reports, and satellite images.

**What can you try right now?** Open the live demo, go to **Risk Matrix** and press **Run offline demo**. It shows how the three sources are combined into one 5x5 risk table. All demo data is clearly marked *synthetic*.

**What is NOT done yet?** No trained hazard model and no real Karachi photo dataset exist yet, so detection accuracy is **not measured** and the app does not claim any. The evaluation tools (mAP, confusion matrix) are ready for the day real data exists.

**Live demo:** https://YOUR-APP-NAME.streamlit.app

<!-- Screenshots: save images in docs/ and un-comment the lines below
<p align="center">
  <img src="docs/screenshot-risk-matrix.png" width="48%">
  <img src="docs/screenshot-model-lab.png" width="48%">
</p>
-->

**Train your own model:** open `docs/colab_train_krypta.ipynb` in Google Colab (free GPU).

---

## Overview

**KRYPTA** explores whether three cheap, independent evidence streams can be combined into an **auditable** urban-hazard picture for a resource-constrained megacity:

1. **Edge computer vision** — a YOLOv8-nano detector exported to ONNX and run on a CPU/phone, so there is no inference server to pay for.
2. **Community reports (OSINT)** — public civic-hazard posts in standard English and Urdu script (Roman Urdu is deliberately not supported and is refused), collected politely, kept only if they fall inside Karachi's bounding box, geolocated offline and de-duplicated.
3. **Satellite cross-verification** — Sentinel-2 (free, via Microsoft Planetary Computer) NDWI/NDVI change detection to check whether a reported flood left a mark on the ground.

They are fused by a transparent, hand-checkable algorithm into a **5×5 likelihood × impact hazard risk matrix**, stored in SQLite with an **append-only, hash-chained audit ledger** so any later edit is detectable.

The project is built around one principle:

> **A system should clearly distinguish what it knows, what it estimates, what it has measured, and what it does not yet know.**

Detection confidence, evidence strength and risk stay separate quantities; "no information" (clouds, unobservable hazard) is never confused with "no hazard"; and every score ships with the numbers that produced it.

The system is a foundation for real-world data collection — **not** a claim that Karachi's infrastructure can already be reliably detected or predicted by this prototype.

**Pipeline:** Detection → Tracking → *Community reports* → *Satellite verification* → Evidence Fusion → Geospatial Reasoning → Risk Matrix → Evaluation

Full write-up (motivation, related work, methodology, limitations): `docs/research_report.md`. Technical spec of the v2 modules: `docs/multimodal_fusion.md`.

---

## Why Karachi?

In December 2025, *Dawn* reported that **23 people, including 8 children, had died in Karachi that year after falling into open manholes and uncovered sewers** — a recurring, documented problem, not a hypothetical one. Waterlogging from blocked drains is a second, well-documented failure mode (see `docs/research_report.md`).

KRYPTA is an attempt to explore whether a low-cost technical layer could eventually *complement* existing infrastructure-monitoring processes. It is **not** intended to replace municipal inspection, emergency services, engineers, or official infrastructure databases.

---

## What the System Does

### 1. Edge ML runtime (`computer_vision/edge_onnx.py`)
YOLOv8-nano → ONNX → ONNX Runtime on CPU. Aspect-preserving letterbox, single-call preprocessing, YOLOv8 head decoding (raw and NMS-free exports), NumPy class-aware NMS with a bounded candidate count, ORT session tuned for edge (full graph optimisation, ≤ 4 threads, no idle spinning), latency benchmark (p50/p95/FPS), and **static INT8 quantization** that refuses to run without real calibration images and is always followed by an INT8-vs-FP32 agreement check. The registry prefers `models/custom/*.onnx`, then `*.pt`, then the COCO baseline; a model's *identity* comes from its own class names, so a COCO ONNX is never shown as a "Karachi hazard model". Training/export/quantization run on free Colab/Kaggle (`scripts/train_edge_model.py`); the deployed app needs only `onnxruntime`.

**Limitation:** no trained pothole / open-manhole / sewage weights ship with this repository — that needs a properly collected, consented, geotagged, labelled dataset. The module is the deployment path for the weights you train.

### 2. OSINT pipeline (`scripts/osint_pipeline.py`, `scripts/osint_text.py`, `geospatial/gazetteer.py`)
Asynchronous, polite collection (robots.txt incl. Crawl-delay, per-host rate limit, retries with exponential backoff + jitter, circuit breaker, size caps) of RSS/Atom and CSS-selector HTML sources (optional Playwright for JavaScript pages). A deterministic **mock stream** simulates a rate-limited public feed so everything runs offline. Posts get **embedding-based** hazard/urgency/sentiment scores (ONNX multilingual sentence encoder when installed, dependency-free n-gram fallback otherwise) with a negation / intensity parser and a rule-based sarcasm detector (high-intensity praise paired with a hazard term) for English and Urdu script, an explicit English<->Urdu alignment dictionary, a strict Karachi bounding-box filter (lat 24.75-25.15, lon 66.85-67.35) that drops out-of-area reports, offline geocoding (explicit coordinates, map links, or a Karachi neighbourhood gazetteer with an explicit uncertainty radius), salted author pseudonyms, redaction of emails/phones/@mentions, and near-duplicate suppression so a viral copy-paste cannot fake corroboration.

**Limitations:** the bundled fallback embedder is orthographic, not semantic (install the ONNX encoder for real cross-lingual matching, see `docs/multimodal_fusion.md` section 6.3); sarcasm and long-range negation still fool it; thresholds are untuned on real Karachi text; gazetteer coordinates are approximate. **Scrape only what you are allowed to** — most social networks forbid it in their terms; prefer RSS, official complaint portals and open data.

### 3. Satellite fusion (`geospatial/satellite.py`)
For a strong, located report of area-scale waterlogging, fetch the clear Sentinel-2 L2A scene nearest the report and a median composite of clear dry-period scenes, mask clouds with the SCL band, compute **NDWI** (McFeeters 1996), **MNDWI** (Xu 2006) and **NDVI** (Tucker 1979), and unmix each pixel into water / vegetation / impervious / shade fractions (**fully constrained linear spectral mixture analysis**) and count *newly wet* pixels after a **structural shadow mask** removes thin dark strips beside bright roofs (the classic false 'water' in dense cities); the NDWI method remains available with `KP_SAT_METHOD=ndwi`. Four explicit verdicts: `CONFIRMED_WET`, `NO_CHANGE`, `INCONCLUSIVE` (clouds / no scene / provider error), `NOT_APPLICABLE` (potholes and manholes are smaller than a 10 m pixel). Results are cached per ~550 m cell to be kind to the free API, and every result carries a digest.

**Limitations:** a 10 m pixel cannot see narrow street flooding; floods come with clouds; revisit takes days; thresholds are expert-set, not calibrated. The live provider needs network access and the optional packages in `requirements-satellite.txt`; an offline, clearly-labelled synthetic provider is used for tests and demos.

### 4. Multi-modal evidence fusion (`risk_engine/fusion.py`)
Capped, time-decayed **noisy-OR over independent sources** (one image / one author counts once), then across modalities; an explicit, bounded contradiction rule when clear satellite imagery of an observable hazard shows no change; impact computed only from *known* components (unknowns are dropped and flagged, never guessed). The output is a 5×5 likelihood × impact matrix with per-modality strengths, leave-one-out marginal contributions, flags, a plain-text explanation generated from the numbers, and an input digest + configuration fingerprint. Stored in append-only SQLite tables and recorded in a hash-chained ledger (optionally HMAC-keyed). **Tamper-evident, not tamper-proof** — see `docs/multimodal_fusion.md` for exactly what is and is not guaranteed.

### 4b. Robustness, calibration and privacy (v2.1)
* **Sensitivity (`evaluation/simulation.py`, *Sensitivity* page):** 10,000-draw Monte-Carlo perturbation of every fusion parameter -> 95% intervals for each cell's likelihood/impact/risk, category stability, a variance-tolerance ladder and a leave-one-out matrix (CV vs OSINT vs satellite). An optional Metropolis calibration of source reliability needs real field-checked labels.
* **INT8 pipeline (`scripts/dataset_formatter.py`):** Karachi-lighting augmentation -> 50-image calibration set -> static INT8 -> raw-tensor agreement (cosine, relative L2, SQNR, top-k overlap), latency and pass/fail gates asserted in pytest.
* **Location privacy (`geospatial/gazetteer.py`, `database/db.py`, *Location Privacy* page):** planar-Laplace geo-indistinguishability on exact report coordinates (mean displacement ~144 m, hard cap 666 m), sticky per-author noise, uncertainty-aware grouping. Perfect clustering under local differential privacy is impossible; the trade-off is documented.

### 4c. Production modules (v2.2 / v2.3)
* **mAP evaluator (`evaluation/metrics.py::calculate_map`):** COCO-style mAP@0.5 and mAP@0.5:0.95 in pure NumPy (per-class greedy matching, 101-point interpolation or VOC area, duplicates counted as false positives) plus a per-class table. Shown in *Model Lab*, together with a confusion matrix (`confusion_matrix`: wrong-class mix-ups, false alarms and missed objects).
* **Karachi bounding box (`geospatial/gazetteer.py::is_within_karachi`):** strict administrative bbox lat 24.75-25.15, lon 66.85-67.35 applied to OSINT, fusion and privacy code; rejections are logged as `SPATIAL_REJECTION`. The wider `KARACHI_BBOX` remains the satellite AOI.
* **English + Urdu-script text (`scripts/osint_text.py`):** bilingual alignment dictionary, deterministic lexicon layer next to embedding similarity, and a rule-based sarcasm flag (high-intensity praise + un-negated hazard -> `needs_review`). **Roman Urdu is not supported**: it is detected and refused (`unsupported_language`), never silently scored.
* **Ledger snapshot and rollback (`database/db.py`):** the chain is verified and a signed snapshot (`krypta_backup.db`, SHA-256 manifest, HMAC when `KP_LEDGER_KEY` is set) is taken before every append. On tamper: CRITICAL log, quarantine copy of the bad DB, automatic rollback, `LedgerTamperError`, and a red alert in the UI. Limits: the newest append can be lost on rollback, and an attacker with full machine control and no key is not stopped.
* **Satellite failover (`geospatial/satellite.py::FailoverSatelliteVerifier`):** if the live provider errors or hits quota, the app switches to the synthetic simulator (300 s cooldown). The result stays `is_synthetic=True` with `fallback_reason`; the UI says so plainly.
* **Demo polish:** sidebar engine-status badge (truthful second line: custom weights loaded or not), always-visible SYNTHETIC badge, and a collapsed *System Diagnostic Integrity & Data Origin Disclosure* expander.

### 4d. Readiness, provenance and calibration gates (v2.4)
Infrastructure that makes the prototype honest about what it does *not* have (details: `docs/multimodal_fusion.md` section 8):
* **Hazard model registry** (`computer_vision/model_registry.py`): validates weights + model card; status `NOT TRAINED` -> `UNVALIDATED` -> `VALIDATED` (real, geographically held-out evaluation required). No weights exist in this repo.
* **Dataset registry** (`scripts/dataset_registry.py`): manifest ingestion with provenance fields, corrupt/duplicate rejection, geographic leakage-free splits, readiness gate. Templates in `docs/`. No real Karachi dataset exists in this repo.
* **Satellite diagnostics** (`geospatial/provider_health.py`): STAC probe with timeout/retries, scene and raster validation; invalid live data is never shown as an observation.
* **Calibration** (`evaluation/calibration.py`): Brier, ECE, reliability bins, isotonic fit, sample-size gate. Without >=200 real independently verified outcomes the status is `UNCALIBRATED` and no probability is reported.
* **Provenance** (`evaluation/provenance.py`): real / cached / sample / synthetic, with mixing guards. The Model Lab page has a *Readiness* section showing all four.

### 5. Original platform (v1, unchanged)
Detection registry, IoU tracking, haversine clustering, the original transparent risk engine, Flood Lab, Traffic Lab, condition-wise error-analysis evaluation, dataset tooling (validation, perceptual-hash duplicates, **geographic** train/val/test split), experiment tracking and the recurring-hotspot rule.

---

## Current Data Status

| Component | Status |
|---|---|
| Detection pipeline, IoU tracking, geospatial clustering, risk engine | **Implemented** |
| SQLite persistence, dataset tooling, evaluation + error analysis, experiment tracking | **Implemented** |
| ONNX edge runtime (decode, NMS, benchmark, registry integration) | **Implemented**, tested end-to-end with a stub ONNX model |
| ONNX export / INT8 quantization | **Implemented — not exercised in the dev sandbox** (needs `ultralytics` / `onnx`); run on Colab and check `compare_models` |
| OSINT pipeline (fetch, parse, analyse, geocode, dedup, store) | **Implemented**, tested offline; live sources are yours to configure |
| Satellite verification — maths, verdict logic, caching, simulator | **Implemented**, tested |
| Satellite verification — live Planetary Computer provider | **Implemented — not exercised in the dev sandbox (no network)**; validate on your machine |
| Evidence fusion + risk matrix + hash-chained ledger | **Implemented**, tested (including tamper detection) |
| Traffic / flood analysis | **Experimental** |
| Hazard-specific trained model | **Not trained** (registry + weight validation implemented; no weights exist) |
| Real Karachi hazard dataset | **Not yet collected** (ingestion, validation, leakage-free splitting implemented) |
| Calibration of fusion weights / satellite thresholds | **Not done** (needs labelled outcomes); calibration tooling and sample-size gate implemented |
| mAP (mAP@0.5, mAP@0.5:0.95, per-class) | **Implemented**, tested on synthetic cases; not run on a real Karachi hazard set |
| Confusion matrix (`evaluation/metrics.py::confusion_matrix`) | **Implemented**, tested on synthetic cases; shown in *Model Lab* after you upload labelled images; not run on a real Karachi hazard set |
| Satellite provider/data validation gates, STAC health probe | **Implemented**, tested offline; **live end-to-end validation still pending (needs network)** |
| Data-origin taxonomy and mixing guards | **Implemented**, tested |
| Karachi bbox filter, English + Urdu text parser, sarcasm rule | **Implemented**, tested; **not validated on real Urdu posts** (Roman Urdu refused by design) |
| Ledger snapshot / automatic rollback + tamper alert | **Implemented**, tested |
| Live-to-synthetic satellite failover | **Implemented**, tested with injected failures; live provider not exercised in sandbox |

## Synthetic Data Policy

Where real observations are unavailable the prototype uses synthetic demonstration data, always explicitly labelled **SYNTHETIC**. Everything the offline demo writes — simulated posts, simulated satellite scenes, simulated CV detections — is stored with `is_synthetic = 1`, shown as such in the UI, and any risk-matrix cell containing synthetic evidence carries the flag `synthetic_data_included`.

## Honesty Statement

> **If the system cannot measure something, it says so.**

Metrics that cannot currently be computed display **NOT EVALUATED**, never an invented number. This repository does not claim detection accuracy, real-world pothole/manhole/sewage detection performance, flood-detection accuracy, government validation, municipal deployment, academic validation, calibrated probabilities, or production-ready emergency prediction. It demonstrates an **engineering, evaluation and audit framework** — not a finished city-scale monitoring system.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt     # light runtime: no PyTorch, CPU only
cp .env.example .env                # then set KP_PRIVACY_SALT (and optionally KP_LEDGER_KEY; KP_LEDGER_BACKUP=1 enables ledger snapshots, KP_LEDGER_BACKUP_PATH overrides the location)
python -m pytest -q                 # the full suite should pass
streamlit run app.py
```

Optional extras:

| Need | Install |
|---|---|
| Live Sentinel-2 verification | `pip install -r requirements-satellite.txt` |
| Training / ONNX export / INT8 / COCO baseline detector | `pip install -r requirements-train.txt` (use a free Colab/Kaggle GPU for training) |
| Running the tests | `pip install -r requirements-dev.txt` |
| JavaScript-rendered OSINT pages | `pip install playwright && playwright install chromium` |

> Without `ultralytics` and without an ONNX model in `models/custom/`, the app starts with **no vision model loaded** (the sidebar says so) — the Risk Matrix, OSINT Feed, Satellite Check and all analytics pages still work.

## Quick start: the multi-modal demo (offline, $0, no network)

1. `streamlit run app.py` → **Risk Matrix** → **Run offline demo**.
   It simulates community posts, simulated Sentinel-2 scenes and simulated CV detections, fuses them, and shows the 5×5 matrix, the map, a per-cell "why this score?", and the integrity audit. Everything is flagged synthetic.
2. **OSINT Feed** → choose *Offline simulator*, pick a satellite mode (*live* falls back to synthetic with a notice if the provider fails), **Run pipeline now**.
3. **Satellite Check** → enter a coordinate (default: Gulshan-e-Iqbal) → **Verify location** to see NDWI/event/baseline/newly-wet panels.
4. Try breaking it (a red tamper alert appears and the ledger rolls back to the last snapshot): in a Python shell, drop a trigger and edit a row of `risk_matrix`, then reopen **Risk Matrix** — the audit panel reports exactly what no longer matches.

## From the command line

```bash
# Edge model: train on free GPU, export, quantize, verify, benchmark
python -m scripts.train_edge_model --data data/hazard_dataset.yaml --epochs 100 --calib data/raw
python -m computer_vision.edge_onnx export   --weights best.pt --out models/custom/hazard_n.onnx
python -m computer_vision.edge_onnx quantize --model models/custom/hazard_n.onnx --calib data/raw --out models/custom/hazard_n.int8.onnx
python -m computer_vision.edge_onnx compare  --fp32 models/custom/hazard_n.onnx --int8 models/custom/hazard_n.int8.onnx --images data/raw
python -m computer_vision.edge_onnx bench    --model models/custom/hazard_n.onnx
python -m computer_vision.edge_onnx infer    --model models/custom/hazard_n.onnx --image road.jpg

# INT8 calibration set + FP32-vs-INT8 verification
python -m scripts.dataset_formatter build --src data/raw --out data/calib --n 50
python -m scripts.dataset_formatter int8  --model models/custom/hazard_n.onnx --src data/raw --work reports/int8

# Monte-Carlo sensitivity of the fused matrix (10,000 draws)
python -m evaluation.simulation --synthetic 60 --n-iter 10000 --out reports/sensitivity.md --anchor

# OSINT
python -m scripts.osint_pipeline --mock 60 --satellite synthetic          # offline
cp data/osint_sources.example.json data/osint_sources.json                 # edit with sources you are allowed to read
python -m scripts.osint_pipeline --sources data/osint_sources.json --once --satellite live
```

From Python / a notebook:

```python
from database.db import connect, fetch_risk_matrix, verify_ledger
from risk_engine.fusion import assess_all, full_audit
conn = connect("data/krypta.db")
assess_all(conn, rainfall_mm=40)          # fuse everything currently stored
fetch_risk_matrix(conn)                   # latest assessment per hazard cell
full_audit(conn)                          # chain + matrix-vs-ledger + evidence digests
```

## Project Structure

```text
krypta/
│
├── app.py                        Streamlit application (17 pages)
├── requirements.txt              light runtime (no PyTorch)
├── requirements-satellite.txt    optional: live Sentinel-2
├── requirements-train.txt        optional: training / ONNX export / COCO baseline
├── requirements-dev.txt          optional: pytest
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
│
├── app_ui/                       Design system + reusable UI components
│   ├── theme.py                  Color tokens, typography, global CSS
│   ├── components.py             Cards, gauges, dossiers, detection rendering
│   └── fusion_pages.py           Risk Matrix, OSINT Feed, Satellite Check, Sensitivity, Privacy, Edge panel
│
├── computer_vision/
│   ├── preprocessing.py          Validation, decode, face blur, frame sampling
│   ├── detection.py              Model registry (ONNX > custom .pt > baseline), benchmarking
│   ├── edge_onnx.py              ONNX Runtime edge detector, export, INT8 quantization, benchmark
│   └── tracking.py               IoU-based temporal tracking
│
├── config/
│   └── __init__.py               All tunable weights/thresholds — nothing hard-coded inline
│
├── risk_engine/
│   ├── scoring.py                Risk scoring, evidence confidence, road health
│   ├── fusion.py                 Multi-modal evidence fusion -> 5x5 risk matrix, integrity audits
│   └── traffic.py                Vehicle density categorization
│
├── geospatial/
│   ├── clustering.py             Haversine clustering, coordinate validation
│   ├── gazetteer.py              Offline Karachi geocoder + planar-Laplace location privacy
│   └── satellite.py              Sentinel-2 LSMA unmixing, shadow mask, NDWI fallback, providers, caching
│
├── database/
│   └── db.py                     SQLite schema, helpers, append-only triggers, hash-chained ledger
│
├── evaluation/
│   ├── metrics.py                Precision/Recall/F1, IoU matching, condition-wise error analysis
│   └── simulation.py             Monte-Carlo sensitivity, leave-one-out matrix, Metropolis calibration
│
├── prediction/
│   └── hotspots.py               Recurring-hotspot flagging (recurrence rule)
│
├── .github/workflows/
│   └── tests.yml                 CI: runs the pytest suite on every push (Python 3.11 + 3.12)
│
├── experiments/
│   └── tracker.py                Real experiment logger (log.json created on first use)
│
├── scripts/
│   ├── generate_demo_data.py     Synthetic demo data + offline multi-modal demo seeder
│   ├── dataset_tools.py          Validation, duplicate detection, geographic split, stats
│   ├── osint_pipeline.py         Async polite scraper, parsers, mock stream, pipeline, CLI
│   ├── osint_text.py             Semantic text analysis (ONNX encoder / n-gram fallback), negation, sarcasm, redaction, dedup
│   ├── dataset_formatter.py      Lighting augmentation, 50-image INT8 calibration set, INT8-vs-FP32 gates
│   └── train_edge_model.py       Train -> export -> quantize on free Colab/Kaggle
│
├── models/
│   └── custom/                   Drop a trained .onnx (preferred) or .pt here to override the baseline
│
├── data/
│   ├── raw/                      Real images go here (git-ignored)
│   ├── annotations/              Ground-truth labels for a real dataset
│   ├── demo/                     Synthetic demonstration CSV
│   ├── hazard_dataset.example.yaml   YOLO dataset config template
│   └── osint_sources.example.json    OSINT source config template
│
├── docs/
│   ├── methodology.md            Technical methodology + limitations
│   ├── colab_train_krypta.ipynb  Colab notebook: train -> ONNX -> mAP + confusion matrix on the test set
│   ├── multimodal_fusion.md      v2 specification: edge runtime, OSINT, satellite, fusion, ledger
│   └── research_report.md        Full research write-up with verified citations
│
└── tests/
    ├── test_core.py              31 original unit tests
    ├── test_v2.py                55 tests: ONNX runtime, OSINT, satellite, fusion, ledger tamper detection
    ├── test_v3.py                LSMA/shadow, Monte-Carlo + Metropolis, semantic text, location privacy
    ├── test_int8_pipeline.py     augmentation, calibration set, tensor agreement, latency, INT8 gates
    ├── test_hazards_brand.py     hazard config/text regressions (false 'resolved', open-gutter), brand checks
    ├── test_v4_modules.py        v2.2: mAP evaluator, Karachi bbox filter, English+Urdu text and sarcasm rule, ledger rollback
    ├── test_v5_demo_polish.py    v2.3: live->synthetic satellite failover, engine badge and disclosure wiring
    ├── test_v6_readiness.py      v2.4: model registry, dataset registry, satellite validation, calibration, provenance
    ├── test_v7_confusion.py      confusion matrix: diagonal, wrong-class, false alarms, misses, duplicates
    └── tiny_onnx.py              Builds a stub ONNX model (no `onnx` package needed) for runtime tests
```

## Database (v2 tables)

| Table | Purpose |
|---|---|
| `osint_posts` | Redacted community reports with pseudonymous author, hazard/urgency/signal, location + radius, `content_sha256`, `duplicate_of`, `is_synthetic`. `UNIQUE(platform, post_id)`; updates blocked. |
| `satellite_checks` | Verdict, support/quality, scene ids, full NDWI/NDVI metrics, `result_sha256`, provider, `is_synthetic`; updates blocked. |
| `evidence_ledger` | Append-only hash chain (SHA-256, or HMAC-SHA-256 with `KP_LEDGER_KEY`); updates and deletes blocked. |
| `risk_matrix` | One immutable row per assessment: strengths, contributions, E, impact, bands, category, score, flags, explanation, `inputs_digest`, ledger link, algorithm version, config fingerprint. |

Original v1 tables (`incidents`, `observations`, `detections`, …) are unchanged. Full column lists: `database/db.py`.

## Using the Dataset Tools

```python
from scripts.dataset_tools import dataset_summary, validate_images, detect_duplicates, geographic_split
dataset_summary("data/raw")           # image count, corrupted count, resolution spread
validate_images("data/raw")           # which files fail to decode
detect_duplicates("data/raw")         # near-duplicate pairs via perceptual hashing
geographic_split(records)             # train/val/test by location, not randomly — avoids leakage
```

## Logging an Experiment

```python
from experiments.tracker import log_experiment, list_experiments
log_experiment("hazard-n-v1", model="hazard_n.onnx", dataset_version="v0", params={"imgsz": 640}, metrics={"f1": 0.0})
list_experiments()
```

## Evaluating a Real Model

1. Collect consented, geotagged Karachi hazard images; split with `geographic_split`; label as `pothole / open_manhole / sewage_overflow` (`data/hazard_dataset.example.yaml`).
2. Train on free Colab/Kaggle with `scripts/train_edge_model.py` (exports ONNX; add `--calib` for INT8).
3. Copy the `.onnx` into `models/custom/` — the app auto-detects it, no code changes. The Model Lab page benchmarks it on your machine.
4. In **Model Lab**, upload held-out labelled images plus a ground-truth JSON for real Precision/Recall/F1 and condition-wise error analysis (`rain`, `low_light`, `blur`, `occlusion`, …). Only then does the fused matrix reflect a validated detector.

## Privacy, Ethics and Responsible Use

* No face recognition, person identification or license-plate identification is implemented or planned; faces are blurred before analysis (best-effort).
* OSINT: public pages only, robots.txt honoured, rate-limited, identifiable User-Agent; author handles salted-hashed (set `KP_PRIVACY_SALT`), emails/phones/@mentions removed, **exact coordinates displaced by local differential privacy and scrubbed from stored text** (see `docs/multimodal_fusion.md` 6.5), images not downloaded. Reports describe places, not people.
* Respect each source's terms of service. This tool must not be pointed at platforms that prohibit scraping.
* Risk scores are experimental and **not** an official safety rating. Do not use them for emergency decisions.

## License

MIT — see `LICENSE`.
