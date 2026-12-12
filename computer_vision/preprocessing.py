import io
import os
import tempfile

import cv2, numpy as np
from config import MAX_IMAGE_MB, MAX_VIDEO_MB, MAX_FILES, MAX_EVAL_FILES, MAX_IMAGE_PIXELS, MAX_JSON_MB

class InvalidInput(ValueError): pass

def validate_upload(name, size_bytes, kind):
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    ok = {"image": {"jpg", "jpeg", "png"}, "video": {"mp4", "avi", "mov"}}[kind]
    if ext not in ok: raise InvalidInput(f"Unsupported {kind} type: .{ext}")
    lim = (MAX_IMAGE_MB if kind == "image" else MAX_VIDEO_MB) * 1024 * 1024
    if size_bytes > lim: raise InvalidInput("File too large")
    if size_bytes == 0: raise InvalidInput("Empty file")
    return True

def validate_count(n):
    if n > MAX_FILES: raise InvalidInput(f"Max {MAX_FILES} files")

def validate_eval_count(n):
    """Model Lab evaluation sets may be larger than a normal analysis batch (MAX_FILES)."""
    if n > MAX_EVAL_FILES: raise InvalidInput(f"Max {MAX_EVAL_FILES} images per evaluation")

def validate_json_upload(size_bytes):
    if size_bytes == 0: raise InvalidInput("Empty JSON file")
    if size_bytes > MAX_JSON_MB * 1024 * 1024: raise InvalidInput(f"JSON file larger than {MAX_JSON_MB} MB")

def decode_image(data: bytes):
    if not data: raise InvalidInput("Corrupted or unreadable image")
    from PIL import Image
    try:                                    # read only the header: refuse "decompression bombs" before allocating RAM
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        too_big = w * h > MAX_IMAGE_PIXELS
    except Image.DecompressionBombError:    # PIL's own (much higher) limit tripped: definitely too big
        too_big, w, h = True, "?", "?"
    except Exception:                       # PIL could not parse it - let OpenCV decide below (it raises InvalidInput if corrupt)
        too_big = False
    if too_big:
        raise InvalidInput(f"Image too large ({w}x{h} pixels); the limit is {MAX_IMAGE_PIXELS // 1_000_000} megapixels")
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if img is None: raise InvalidInput("Corrupted or unreadable image")
    return img

def face_blur_available():
    """False on OpenCV >=5, which moved Haar's CascadeClassifier into opencv-contrib."""
    return hasattr(cv2, "CascadeClassifier")

def blur_faces(img):
    """Optional privacy step: Haar-cascade face blur (best effort; does not identify anyone).
    License plates are NOT reliably handled — see docs. Returns the image unchanged, rather
    than crashing, if this OpenCV build has no CascadeClassifier (see face_blur_available())."""
    if not face_blur_available():
        return img
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    out = img.copy()
    for (x, y, w, h) in casc.detectMultiScale(g, 1.1, 5):
        out[y:y+h, x:x+w] = cv2.GaussianBlur(out[y:y+h, x:x+w], (51, 51), 0)
    return out

def sample_frames(path, every_n=15, max_frames=60):
    cap = cv2.VideoCapture(path); frames = []; i = 0
    while cap.isOpened() and len(frames) < max_frames:
        ok, f = cap.read()
        if not ok: break
        if i % every_n == 0: frames.append(f)
        i += 1
    cap.release()
    if not frames: raise InvalidInput("Video has no readable frames")
    return frames


def sample_frames_from_bytes(data: bytes, filename="video.mp4", every_n=15, max_frames=60):
    """sample_frames() for an uploaded video held in memory. The temp file is closed BEFORE OpenCV opens it
    (an open NamedTemporaryFile cannot be reopened on Windows) and is always deleted afterwards."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "mp4"
    fd, path = tempfile.mkstemp(suffix="." + ext)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return sample_frames(path, every_n=every_n, max_frames=max_frames)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
