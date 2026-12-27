![KRYPTA banner](docs/krypta-banner.png)

# KRYPTA

### Karachi Risk & YOLO-driven Platform for Terrain Analysis

**Live app:** https://krypta.streamlit.app/

KRYPTA is an independent research prototype that explores whether low-cost, auditable AI can help map infrastructure risk in Karachi. It is **not** an official municipal system, safety rating or emergency service.

*Author*: **Muhammad Saad Ahmed** ([LinkedIn](https://www.linkedin.com/in/muhammed-saad-ahmed) · [GitHub](https://github.com/muhammed-saad-ahmed))

---

## Why Karachi?

In December 2025, *Dawn* reported that 23 people, including 8 children, had died in Karachi that year after falling into open manholes and uncovered sewers. Waterlogging from blocked drains is another recurring problem. KRYPTA explores how a cheap technical layer could one day *complement* existing inspection work.

## Pothole detection

![Pothole detection in the KRYPTA AI Analysis Lab](docs/pothole-detection.png)

*Example output from the live app. This is a sample road photo, not a Karachi validation result.*

A YOLOv8-nano model was trained for 50 epochs, exported to ONNX and runs on CPU.

| Split | Images |
|---|---|
| Train | 3822 |
| Validation | 1041 |
| Test | 520 |

| Test metric | Result |
|---|---|
| Precision | 0.82 |
| Recall | 0.79 |
| mAP50 | 0.85 |
| mAP50-95 | 0.60 |

**Dataset:** [pothole by -aptue](https://universe.roboflow.com/-aptue/pothole-tt2hy/dataset/1) on Roboflow Universe (CC BY 4.0).

To re-measure these numbers on the test split, run `scripts/verify_metrics.py` (instructions are inside the file).

The test images come from the same public dataset as the training images. The model has **not** been validated on Karachi roads, and it detects potholes only, not manholes or sewage.

## What the system does

1. **Edge computer vision:** an ONNX detector analyses road images and video without a PyTorch inference server.
2. **Community reports (OSINT):** processes public civic-hazard posts in English and Urdu script (Roman Urdu is not supported), with offline geolocation and duplicate suppression.
3. **Satellite cross-check:** uses Sentinel-2 imagery to check area-scale waterlogging. Potholes and manholes are too small for its 10 m pixels.
4. **Evidence fusion:** combines the sources into a 5×5 likelihood × impact risk matrix with a plain-language explanation.
5. **Audit trail:** results are stored in SQLite with a hash-chained ledger (tamper-evident, not tamper-proof).

**Pipeline:** Detection → Tracking → Community reports → Satellite check → Evidence fusion → Risk matrix

## Current status

| Component | Status |
|---|---|
| Pothole model | Trained on public data, loaded in the app |
| ONNX export | Done in Colab |
| Manhole and sewage models | Not trained |
| Real Karachi hazard dataset | Not yet collected |
| Fusion weights and satellite thresholds | Not calibrated |
| Demo data in the app | Synthetic |

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # set KP_PRIVACY_SALT
streamlit run app.py
```

Optional extras: `requirements-satellite.txt` (live Sentinel-2), `requirements-train.txt` (training and export), `requirements-dev.txt` (tests, run with `python -m pytest -q`).

To use your own model, place the `.onnx` file in `models/custom/`. The class names inside the model must name the hazard (for example `pothole`).

## Project structure

```
app.py              Streamlit application
app_ui/             Interface components
computer_vision/    Detection, ONNX runtime, tracking
geospatial/         Clustering, geocoding, satellite checks
risk_engine/        Scoring and evidence fusion
database/           SQLite schema and ledger
evaluation/         Metrics and sensitivity analysis
scripts/            Training, data and OSINT tools
models/custom/      Trained model weights
docs/               Methodology and research report
tests/              Test suite
```

More detail: [research report](docs/research_report.md) · [fusion specification](docs/multimodal_fusion.md)

## Limitations and next steps

- Collect and label consented Karachi road images, then test the model on them.
- Train detectors for open manholes and sewage overflow.
- Calibrate the risk weights with field-checked data.
- Improve face blurring: the AI Analysis Lab uses a best-effort Haar cascade that can miss faces, and licence plates are not blurred. Do not upload media with identifiable people.

## Privacy and responsible use

No face recognition or licence-plate identification is implemented. OSINT collection is limited to public pages and respects robots.txt. Risk scores are experimental and must not be used for emergency decisions.

## License

Code: MIT (see `LICENSE`). The pothole model weights were trained with Ultralytics YOLOv8, which is licensed under AGPL-3.0.
