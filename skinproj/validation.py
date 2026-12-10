"""Input image validation for the application: quality checks + face / skin suitability.

Face detection does NOT guarantee that enough skin information is present, and a failed (frontal) face detection does
NOT mean a close-up skin photograph is unusable. The result therefore has three suitability levels and always carries
warnings instead of making hard promises."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from .quality import detect_face, skin_fraction


def assess_image(pil: Image.Image, min_side=64, cfg_qc=None) -> dict:
    q = {"blur_min": 5.0, "brightness_range": (20, 240), "contrast_min": 6.0}
    if cfg_qc:
        q.update({k: cfg_qc[k] for k in q if k in cfg_qc})
    res = {"usable": True, "image_type": "unknown", "warnings": [], "errors": [], "metrics": {}}
    try:
        im = ImageOps.exif_transpose(pil).convert("RGB")
    except Exception as e:
        return {"usable": False, "image_type": "invalid", "warnings": [], "errors": [f"cannot decode image: {e}"], "metrics": {}}
    w, h = im.size
    if min(w, h) < min_side:
        res["errors"].append(f"image too small ({w}x{h}); minimum side is {min_side}px")
    scale = 256 / max(w, h)
    small = im.resize((max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1 else im
    rgb = np.asarray(small)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur, bright, contrast = float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean()), float(gray.std())
    skin = skin_fraction(rgb)
    face, face_frac = detect_face(rgb)
    res["metrics"] = {"width": w, "height": h, "sharpness": blur, "brightness": bright, "contrast": contrast,
                      "skin_pixel_fraction": skin, "face_detected": face, "face_area_fraction": face_frac}
    if blur < q["blur_min"]:
        res["warnings"].append("image looks very blurry or flat; predictions may be unreliable")
    if bright < q["brightness_range"][0]:
        res["warnings"].append("image is very dark")
    if bright > q["brightness_range"][1]:
        res["warnings"].append("image is overexposed")
    if contrast < q["contrast_min"]:
        res["warnings"].append("very low contrast")
    if face and face_frac >= 0.04:
        res["image_type"] = "full_face"
        if skin < 0.15:
            res["warnings"].append("face found but little skin-coloured area detected (lighting / heavy makeup / filters?)")
    elif skin >= 0.45:
        res["image_type"] = "close_up_skin"
        res["warnings"].append("no full frontal face detected - treated as a close-up skin photograph")
    elif skin >= 0.20:
        res["image_type"] = "uncertain"
        res["warnings"].append("no face detected and limited skin-coloured area: image suitability uncertain")
    else:
        res["image_type"] = "unsuitable"
        res["errors"].append("neither a face nor a skin close-up was detected")
    res["warnings"].append("face / skin-colour checks are heuristics: they cannot guarantee sufficient skin detail "
                           "and can be biased by skin tone and lighting")
    res["usable"] = len(res["errors"]) == 0
    return res
