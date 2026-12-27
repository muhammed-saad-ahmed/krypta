"""Re-measure the bundled pothole model on the dataset's test split (run on Colab).

    pip install ultralytics onnx onnxruntime
    python scripts/verify_metrics.py --data /content/pothole-1/data.yaml

--data is the data.yaml of the Roboflow export (YOLOv8 format) used for training.
Results are written to reports/test_metrics.json.
"""
import argparse
import hashlib
import json
import os

MODEL = "models/custom/pothole_n.onnx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()

    from ultralytics import YOLO

    m = YOLO(a.model, task="detect").val(data=a.data, split="test", imgsz=640, batch=1)
    result = {
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "map_50": round(float(m.box.map50), 4),
        "map_50_95": round(float(m.box.map), 4),
    }
    with open(a.model, "rb") as f:
        result["model_sha256"] = hashlib.sha256(f.read()).hexdigest()
    os.makedirs("reports", exist_ok=True)
    with open("reports/test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
