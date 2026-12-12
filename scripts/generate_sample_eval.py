"""SYNTHETIC SAMPLE for the Model Lab "Evaluate saved predictions" panel.

Builds a made-up ground truth and a made-up set of detector outputs (with realistic mistakes: some missed objects,
some wrong-class labels, some false alarms, slightly shifted boxes) so the mAP / confusion-matrix code can be tried
without any model or photos. It says NOTHING about any real detector or about Karachi.

    python -m scripts.generate_sample_eval        # rewrites data/samples/synthetic_*.json
"""
import json
import os

import numpy as np

CLASSES = ["pothole", "open_manhole", "sewage_overflow"]
W, H = 640, 480


def make_sample(n_images=40, seed=7):
    rng = np.random.default_rng(seed)
    gt, pred = {}, {}
    for i in range(n_images):
        name = f"synthetic_{i:03d}.jpg"
        boxes, dets = [], []
        for _ in range(int(rng.integers(1, 4))):
            w, h = int(rng.integers(50, 180)), int(rng.integers(40, 140))
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            label = str(rng.choice(CLASSES, p=[0.5, 0.25, 0.25]))
            boxes.append({"label": label, "bbox": [x, y, x + w, y + h]})
            if rng.random() < 0.82:                                        # detected (otherwise: a missed hazard)
                shown = label if rng.random() > 0.12 else str(rng.choice([c for c in CLASSES if c != label]))
                j = rng.normal(0, 0.05, 4) * [w, h, w, h]                  # box jitter ~5% of its size
                dets.append({"label": shown, "bbox": [round(float(v), 1) for v in (x + j[0], y + j[1], x + w + j[2], y + h + j[3])],
                             "confidence": round(float(np.clip(rng.normal(0.72, 0.15), 0.3, 0.99)), 3)})
        if rng.random() < 0.3:                                             # a false alarm on empty road
            w, h = int(rng.integers(40, 120)), int(rng.integers(40, 100))
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            dets.append({"label": str(rng.choice(CLASSES)), "bbox": [x, y, x + w, y + h],
                         "confidence": round(float(rng.uniform(0.3, 0.6)), 3)})
        gt[name], pred[name] = boxes, dets
    return gt, pred


if __name__ == "__main__":
    out = os.path.join("data", "samples")
    os.makedirs(out, exist_ok=True)
    g, p = make_sample()
    for fname, obj in (("synthetic_ground_truth.json", g), ("synthetic_predictions.json", p)):
        with open(os.path.join(out, fname), "w") as fh:
            json.dump(obj, fh, indent=1)
    print("written to", out)
