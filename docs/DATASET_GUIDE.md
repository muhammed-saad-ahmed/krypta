# Dataset guide: collecting, labelling and splitting real Karachi hazard photos

This is the step-by-step path from "no data" to "a model whose numbers I can honestly quote".
Back to the [README](../README.md).

**Target:** at least **500 real images**, at least **100 per class**, half of them checked by a second person.
These are the same thresholds `scripts/dataset_registry.py` uses for its readiness gate
(`MIN_REAL_IMAGES = 500`, `MIN_PER_CLASS = 100`, `MIN_VERIFIED_FRACTION = 0.5`). Fewer images still train something,
but the app will report the dataset as **NOT READY** and you should not quote accuracy from it.

Classes: `pothole`, `open_manhole`, `sewage_overflow` (see `data/hazard_dataset.example.yaml`).

---

## 1. Collect photos (safely and legally)

* Take the photos yourself or with the written consent of the person who took them. Do not scrape social media.
* **Never stand on the road.** Photograph from the pavement, from a parked car, or from a safe distance.
  A photo is not worth an injury, and an open manhole is dangerous precisely because people step near it.
* Vary things on purpose: daylight and dusk, dry and wet roads, near and far, different areas of the city, different
  phones. A model trained on one street in one light learns that street.
* Aim for roughly balanced classes. Open manholes and sewage overflow are rarer than potholes, so look for them
  deliberately and keep a count per class.
* Keep GPS on (or write down the area) for every photo. You need a location for the split in step 5.
* Avoid faces and number plates in the frame. If one is visible, crop or skip the photo.
* Save as `.jpg` or `.png`. The app refuses other formats and anything over 10 MB.

Public datasets (for example RDD2020, cited in `docs/research_report.md`) can add potholes for pre-training, but they
contain no manholes or sewage and they are not Karachi. Treat them as a warm-up, not as the evidence.

## 2. Check the images

```bash
python - <<'PY'
from scripts.dataset_tools import dataset_summary, validate_images, detect_duplicates
print(dataset_summary("data/raw"))      # how many images, resolution spread
print(validate_images("data/raw"))      # files that fail to decode
print(detect_duplicates("data/raw"))    # near-duplicate pairs (burst shots of the same hole)
PY
```

Delete corrupted files and keep one photo from each near-duplicate group. Burst shots of the same pothole inflate the
score if one lands in training and its twin lands in testing.

## 3. Write the manifest (provenance)

Copy `docs/dataset_manifest_template.csv` and add one row per image. The columns are not paperwork: they are what lets
you say, later, *where each image came from and who checked the label*.

| Column | Meaning |
|---|---|
| `image` | path relative to the dataset folder |
| `lat`, `lon` | where it was taken (decimal degrees; Karachi is about lat 24.75–25.15, lon 66.85–67.35) |
| `collected_on` | ISO date, for example `2026-01-15` |
| `source` | who took it, for example `own phone survey` |
| `annotation_source` | who drew the boxes, for example `manual (annotator A)` |
| `verification_status` | `unverified`, `single_reviewer` or `independent_verified` |
| `origin` | `real` for real photos (`synthetic` images never count toward readiness) |
| `license` | for example `own work` |
| `labels` | the classes present, optional |

```bash
python - <<'PY'
from scripts.dataset_registry import ingest, split_by_geography, leakage_report, readiness_report
res = ingest("data/manifest.csv", root="data/raw")
print({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()})
PY
```

Then check `readiness_report(res["accepted"], res["rejected"], splits)["ready_for_training"]`. Read the rejection reasons in `res["rejected"]` and fix those rows.

## 4. Label the boxes

Use **Roboflow** (free tier) or **LabelImg**. Draw one tight box per hazard and export in **YOLOv8** format
(one `.txt` per image, each line `class cx cy w h`, values between 0 and 1).

Labelling rules, written down before you start so every box is consistent:

* Box the whole hazard, not just the darkest part. Do not box shadows or patches that are already repaired.
* An open manhole means the cover is missing or visibly displaced. A closed cover is **not** a hazard: leave it
  unboxed, it helps the model learn the difference.
* If you cannot tell what it is, skip the box instead of guessing. A wrong label is worse than a missing one.
* Have a second person re-check at least half of the images and mark those rows `independent_verified`.

## 5. Split by location, not at random

A random split puts photos of the same street in both training and testing, so the test score looks great and means
nothing. Split by **area**:

```bash
python - <<'PY'
from scripts.dataset_registry import ingest, split_by_geography, leakage_report
res = ingest("data/manifest.csv", root="data/raw")
splits = split_by_geography(res["accepted"])
print({k: len(v) for k, v in splits.items()})
print(leakage_report(splits))           # must say 'clean': True (no location shared between train / val / test)
PY
```

Then arrange the files into the folder layout YOLO expects and the Colab notebook checks for:

```
hazard_dataset/
  images/train   images/val   images/test
  labels/train   labels/val   labels/test
```

The **test** split is touched exactly once, at the very end. Do not tune anything on it.

## 6. Train

Open `docs/colab_train_krypta.ipynb` in Google Colab, choose **Runtime → Change runtime type → T4 GPU**, upload
`hazard_dataset/` to Google Drive and run the cells in order. It trains, exports ONNX and scores the **test** images with
the same mAP and confusion-matrix code the app uses. It writes `test_metrics.json`: keep that file as your proof.

## 7. Use the result

1. Put the downloaded `.onnx` file into `models/custom/` (it is git-ignored on purpose: attach it to a GitHub Release
   instead of committing it).
2. Open **Model Lab** in the app. Use **Evaluate saved predictions** with your test ground truth and the model's
   predictions, or upload the labelled test images directly.
3. Write the numbers into the README's data-status table **only if they came from the held-out, geographically separate
   test set**, and say how many images that was.

## Common mistakes

* Random split instead of a location split (the number is inflated).
* Quoting mAP from the validation set that was used to pick the best epoch.
* Fewer than about 100 test images (the number jumps around too much to mean anything).
* All photos from one street, one phone and one time of day.
* Calling the model "validated" without independent label checks.
