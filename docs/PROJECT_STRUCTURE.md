# Project structure and database

(Moved out of the README to keep it short. Back to the [README](../README.md).)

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
│   ├── generate_sample_eval.py   SYNTHETIC sample (ground truth + predictions) for the Model Lab saved-predictions panel
│   └── train_edge_model.py       Train -> export -> quantize on free Colab/Kaggle
│
├── models/
│   └── custom/                   Drop a trained .onnx (preferred) or .pt here to override the baseline
│
├── data/
│   ├── raw/                      Real images go here (git-ignored)
│   ├── annotations/              Ground-truth labels for a real dataset
│   ├── demo/                     Synthetic demonstration CSV
│   ├── samples/                  synthetic_ground_truth.json + synthetic_predictions.json (made-up, for trying Model Lab)
│   ├── hazard_dataset.example.yaml   YOLO dataset config template
│   └── osint_sources.example.json    OSINT source config template
│
├── docs/
│   ├── methodology.md            Technical methodology + limitations
│   ├── colab_train_krypta.ipynb  Colab notebook: train -> ONNX -> mAP + confusion matrix on the test set
│   ├── DATASET_GUIDE.md          how to collect, label and split real Karachi hazard photos (step by step)
│   ├── FEATURES.md               every module in detail (moved out of the README)
│   ├── PROJECT_STRUCTURE.md      this file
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
    ├── test_v8_hardening.py      NaN/missing data, upload limits, tracker and cluster edge cases, saved-prediction evaluation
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
