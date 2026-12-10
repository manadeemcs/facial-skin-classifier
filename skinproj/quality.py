"""Per-image analysis: decodability, size, sharpness, exposure, skin fraction, face presence, SHA-256 and perceptual
hashes (computed in one pass so every image is read once)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .utils import log, sha256_file

import os
import threading

_TLS = threading.local()          # CascadeClassifier is NOT thread-safe -> one instance per thread
_CASCADE_WARNED = False


def _cascade():
    """Haar frontal-face cascade (bundled with opencv-python). Returns None when the data file is unavailable; face
    detection is then reported as 'not detected' and a warning is printed (the pipeline does not depend on it)."""
    global _CASCADE_WARNED
    if getattr(_TLS, "cascade", None) is None:
        cands = [os.environ.get("SKIN_CASCADE_PATH", "")]
        if hasattr(cv2, "data"):
            cands.append(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        _TLS.cascade = False
        for c in cands:
            if c and os.path.exists(c):
                cc = cv2.CascadeClassifier(c)
                if not cc.empty():
                    _TLS.cascade = cc
                    break
        if _TLS.cascade is False and not _CASCADE_WARNED:
            _CASCADE_WARNED = True
            print("WARNING: Haar cascade file not found - face detection disabled (set SKIN_CASCADE_PATH).")
    return _TLS.cascade or None


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """k in 0..7: rotations (0-3) and mirrored rotations (4-7). Same function is used for hashes and thumbnails."""
    b = np.fliplr(a) if k >= 4 else a
    return np.rot90(b, k % 4)


def skin_mask_ycrcb(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127)) > 0


def skin_fraction(rgb: np.ndarray) -> float:
    """Rough YCrCb skin-colour fraction. Heuristic: biased across skin tones/lighting; used only as a coarse screen."""
    return float(skin_mask_ycrcb(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).mean())


def detect_face(rgb: np.ndarray):
    """Returns (found, largest face area fraction). Haar cascade: frontal faces only."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    casc = _cascade()
    if casc is None:
        return False, 0.0
    try:
        faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    except cv2.error:
        return False, 0.0
    if len(faces) == 0:
        return False, 0.0
    area = max(w * h for (_, _, w, h) in faces)
    return True, float(area) / float(gray.shape[0] * gray.shape[1])


def phash64(gray32: np.ndarray) -> int:
    d = cv2.dct(gray32.astype(np.float32))[:8, :8]
    bits = (d > np.median(d)).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def dhash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def analyze_one(path: str, side: int = 256) -> dict:
    out = {"path": path, "ok": False, "error": ""}
    try:
        fbytes = Path(path).stat().st_size
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            fmt = im.format
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            scale = side / max(w, h)
            small = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BILINEAR) \
                if scale < 1 else im
            rgb = np.asarray(small)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        face, face_frac = detect_face(rgb)
        g32 = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        t16 = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        out.update({
            "ok": True, "width": w, "height": h, "file_bytes": fbytes, "fmt": fmt,
            "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness": float(gray.mean()), "contrast": float(gray.std()),
            "skin_frac": skin_fraction(rgb), "face_found": bool(face), "face_frac": face_frac,
            "mean_r": float(rgb[..., 0].mean()), "mean_g": float(rgb[..., 1].mean()), "mean_b": float(rgb[..., 2].mean()),
            "sha256": sha256_file(path),
            "phash_variants": np.array([phash64(dihedral(g32, k)) for k in range(8)], dtype=np.uint64),
            "dhash": np.uint64(dhash64(gray)),
            "thumb": t16,
        })
    except Exception as e:  # corrupt / unreadable image: recorded, never silently skipped
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def analyze_images(df: pd.DataFrame, side=256, workers=8):
    """Returns (analysis DataFrame aligned with df.index, hash arrays dict)."""
    paths = df["path"].tolist()
    log(f"Analysing {len(paths)} images (quality + hashes) with {workers} threads ...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda p: analyze_one(p, side), paths))
    n = len(res)
    ph = np.zeros((n, 8), dtype=np.uint64)
    dh = np.zeros(n, dtype=np.uint64)
    th = np.zeros((n, 16, 16), dtype=np.float32)
    rows = []
    for i, r in enumerate(res):
        if r["ok"]:
            ph[i], dh[i], th[i] = r.pop("phash_variants"), r.pop("dhash"), r.pop("thumb")
        r.pop("path", None)
        rows.append(r)
    an = pd.DataFrame(rows, index=df.index)
    return an, {"phash": ph, "dhash": dh, "thumb": th}


def qc_reasons(row, cfg: dict, strict_clear: bool = False) -> str:
    q = cfg["qc"]
    if not row.get("ok", False):
        return "corrupt_or_unreadable"
    rs = []
    if min(row["width"], row["height"]) < q["min_side"]:
        rs.append("too_small")
    if row["blur"] < q["blur_min"]:
        rs.append("too_blurry_or_flat")
    if row["brightness"] < q["brightness_range"][0]:
        rs.append("too_dark")
    if row["brightness"] > q["brightness_range"][1]:
        rs.append("too_bright")
    if row["contrast"] < q["contrast_min"]:
        rs.append("low_contrast")
    if strict_clear:
        c = cfg["clear_skin"]
        if min(row["width"], row["height"]) < c["min_side"]:
            rs.append("clear_too_small")
        if row["skin_frac"] < c["min_skin_frac"]:
            rs.append("clear_low_skin_fraction")
    return ";".join(rs)
