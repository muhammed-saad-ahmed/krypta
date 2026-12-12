<p align="center">
  <img src="docs/krypta-banner.png" alt="KRYPTA - Karachi Risk & YOLO-driven Platform for Terrain Analysis" width="100%">
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-2.5.0-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Python" src="https://img.shields.io/badge/built%20with-Python%20%2B%20Streamlit-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Cost" src="https://img.shields.io/badge/cost-%240%20free%20tools-3DD6F5?style=flat-square&labelColor=0C111A">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-F5A524?style=flat-square&labelColor=0C111A">
  <a href="https://github.com/muhammed-saad-ahmed/krypta/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/muhammed-saad-ahmed/krypta/actions/workflows/tests.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="https://krypta.streamlit.app/">Live demo</a> &nbsp;·&nbsp;
  <a href="#what-it-does">What it does</a> &nbsp;·&nbsp;
  <a href="#current-data-status">Status</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#train-your-own-model">Train a model</a> &nbsp;·&nbsp;
  <a href="#honesty-statement">Honesty</a>
</p>

# KRYPTA
### Karachi Risk & YOLO-driven Platform for Terrain Analysis

> **An independent research prototype exploring low-cost, auditable AI infrastructure-risk intelligence for Karachi.**
>
> *Not an official municipal system, safety rating, government service, or production-ready hazard detection system.*

**Author:** Muhammad Saad Ahmed ([LinkedIn](https://www.linkedin.com/in/muhammed-saad-ahmed) · [GitHub](https://github.com/muhammed-saad-ahmed)) &nbsp;·&nbsp; **Version:** 2.5.0 &nbsp;·&nbsp; **License:** MIT

---

## In 30 seconds

**What is it?** A research prototype that tries to spot dangerous road and sewage problems in Karachi (open manholes, potholes, flooding) by combining three cheap sources: photos, public community reports, and satellite images.

**What can you try right now?** Open the **[live demo](https://krypta.streamlit.app/)**, go to **Risk Matrix** and press **Run offline demo**. It shows how the three sources are combined into one 5x5 risk table. Then open **Model Lab**, tick *Use the built-in SYNTHETIC sample* and see mAP and a confusion matrix. All demo data is clearly marked *synthetic*.

**What is NOT done yet?** There is no trained hazard model and no real Karachi photo dataset yet, so detection accuracy is **not measured** and the app claims none. The evaluation tools (mAP, confusion matrix) and the training notebook are ready for the day real data exists.

<!-- Screenshots: save images in docs/ and un-comment the lines below
<p align="center">
  <img src="docs/screenshot-risk-matrix.png" width="48%">
  <img src="docs/screenshot-model-lab.png" width="48%">
</p>
-->

---

## Why Karachi?

In December 2025, *Dawn* reported that **23 people, including 8 children, had died in Karachi that year after falling into open manholes and uncovered sewers**. Waterlogging from blocked drains is a second, well-documented failure mode (see `docs/research_report.md`). KRYPTA explores whether a low-cost technical layer could *complement* existing inspection work. It is **not** meant to replace municipal inspection, emergency services, engineers or official databases.

## What it does

Three independent evidence streams, fused by a transparent, hand-checkable algorithm into a **5x5 likelihood x impact risk matrix**, stored in SQLite with an **append-only, hash-chained audit ledger** so any later edit is detectable.

| Stream / part | What it does | Code |
|---|---|---|
| **Edge computer vision** | YOLOv8-nano exported to ONNX, runs on CPU (no inference server), optional INT8 | `computer_vision/edge_onnx.py` |
| **Community reports (OSINT)** | Public civic-hazard posts in English and Urdu script (Roman Urdu is deliberately refused), polite collection, kept only inside Karachi's bounding box, geolocated offline, de-duplicated, location-privacy noise | `scripts/osint_*.py`, `geospatial/gazetteer.py` |
| **Satellite check** | Free Sentinel-2 NDWI/NDVI change detection to see whether a reported flood left a mark | `geospatial/satellite.py` |
| **Evidence fusion** | Time-decayed noisy-OR per source, then across sources; unknowns are flagged, never guessed | `risk_engine/fusion.py` |
| **Evaluation** | COCO-style mAP, confusion matrix, per-class numbers, condition-wise error analysis, Monte-Carlo sensitivity, calibration gates | `evaluation/` |
| **Honesty layer** | Model/dataset registries, provenance (real / cached / sample / synthetic), readiness gates, NOT EVALUATED labels | `computer_vision/model_registry.py`, `scripts/dataset_registry.py`, `evaluation/provenance.py` |

Every module, its limits and its design reasons: **[docs/FEATURES.md](docs/FEATURES.md)**. Technical specification: `docs/multimodal_fusion.md`. Full write-up with citations: `docs/research_report.md`.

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
| Saved-prediction evaluation in *Model Lab* (no model needed), synthetic sample data | **Implemented**, tested; the sample is made-up and says nothing about any real model |
| Input hardening (NaN/missing values, upload size and pixel limits, Windows-safe video handling) | **Implemented**, tested |
| Satellite provider/data validation gates, STAC health probe | **Implemented**, tested offline; **live end-to-end validation still pending (needs network)** |
| Data-origin taxonomy and mixing guards | **Implemented**, tested |
| Karachi bbox filter, English + Urdu text parser, sarcasm rule | **Implemented**, tested; **not validated on real Urdu posts** (Roman Urdu refused by design) |
| Ledger snapshot / automatic rollback + tamper alert | **Implemented**, tested |
| Live-to-synthetic satellite failover | **Implemented**, tested with injected failures; live provider not exercised in sandbox |

## Honesty Statement

> **If the system cannot measure something, it says so.**

Metrics that cannot currently be computed display **NOT EVALUATED**, never an invented number. Everything the offline demo writes (simulated posts, simulated satellite scenes, simulated detections, the Model Lab sample) is stored or shown with an explicit **SYNTHETIC** flag, and any risk-matrix cell containing synthetic evidence carries `synthetic_data_included`. This repository does not claim detection accuracy, real-world pothole/manhole/sewage detection performance, flood-detection accuracy, government validation, municipal deployment, academic validation, calibrated probabilities, or production-ready emergency prediction. It demonstrates an **engineering, evaluation and audit framework**, not a finished city-scale monitoring system.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt     # light runtime: no PyTorch, CPU only
cp .env.example .env                # then set KP_PRIVACY_SALT (and optionally KP_LEDGER_KEY; KP_LEDGER_BACKUP=1 enables ledger snapshots)
python -m pytest -q                 # the full suite should pass
streamlit run app.py
```

| Optional extra | Install |
|---|---|
| Live Sentinel-2 verification | `pip install -r requirements-satellite.txt` |
| Training / ONNX export / INT8 / COCO baseline detector | `pip install -r requirements-train.txt` (use a free Colab/Kaggle GPU) |
| Running the tests | `pip install -r requirements-dev.txt` |
| JavaScript-rendered OSINT pages | `pip install playwright && playwright install chromium` |

> Without `ultralytics` and without an ONNX model in `models/custom/`, the app starts with **no vision model loaded** (the sidebar says so). The Risk Matrix, OSINT Feed, Satellite Check, Model Lab (saved predictions) and all analytics pages still work.

## Quick start (offline, $0, no network)

1. `streamlit run app.py` -> **Risk Matrix** -> **Run offline demo**: simulated posts, satellite scenes and detections are fused into the 5x5 matrix, with a map, a per-cell "why this score?", and an integrity audit.
2. **OSINT Feed** -> *Offline simulator* -> **Run pipeline now**.
3. **Satellite Check** -> enter a coordinate -> **Verify location** (NDWI / event / baseline / newly-wet panels).
4. **Model Lab** -> *Use the built-in SYNTHETIC sample* -> mAP, per-class table and confusion matrix.

## Train your own model

1. Collect, label and split real photos: **[docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md)**.
2. Train on free Colab: open `docs/colab_train_krypta.ipynb`. It trains, exports ONNX and scores the held-out test set with the same mAP/confusion-matrix code the app uses.
3. Copy the `.onnx` into `models/custom/`. The app detects it automatically, no code change.
4. In **Model Lab**, upload labelled test images (or the model's saved predictions) plus a ground-truth JSON for mAP, a confusion matrix and condition-wise error analysis (`rain`, `low_light`, `blur`, `occlusion`, ...).

Only after step 4, on geographically separate images, may you quote a number.

<details>
<summary><b>Command line and Python examples</b></summary>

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

</details>

## Project structure

```text
app.py              Streamlit app (17 pages)         app_ui/        theme, components, fusion pages
computer_vision/    detection, ONNX edge runtime     risk_engine/   scoring, traffic, multi-modal fusion
geospatial/         gazetteer, satellite, privacy    evaluation/    mAP, confusion matrix, calibration
scripts/            OSINT, dataset tools, training   database/      SQLite + hash-chained ledger
docs/               guides, notebook, research       tests/         pytest suite (runs in CI)
```

Full tree and database tables: **[docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)**.

## Privacy, Ethics and Responsible Use

* No face recognition, person identification or license-plate identification is implemented or planned; faces are blurred before analysis (best-effort).
* OSINT: public pages only, robots.txt honoured, rate-limited, identifiable User-Agent; author handles salted-hashed (set `KP_PRIVACY_SALT`), emails/phones/@mentions removed, **exact coordinates displaced by local differential privacy and scrubbed from stored text** (see `docs/multimodal_fusion.md` 6.5), images not downloaded. Reports describe places, not people.
* Respect each source's terms of service. This tool must not be pointed at platforms that prohibit scraping.
* Risk scores are experimental and **not** an official safety rating. Do not use them for emergency decisions.

## License

MIT, see `LICENSE`.
