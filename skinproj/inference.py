"""Model loading and inference utilities shared by the evaluation scripts and the Streamlit app."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax

from . import DISCLAIMER
from .data import preprocess_pil
from .utils import load_json, save_json
from .validation import assess_image


class SkinPredictor:
    """Loads <export_dir>/<model_name>/model.keras + meta.json (class names, temperature, size)."""

    def __init__(self, model_dir, confidence_threshold=None):
        from .models import GRADCAM_LAYERS, load_model
        model_dir = Path(model_dir)
        self.meta = load_json(model_dir / "meta.json")
        if not self.meta:
            raise FileNotFoundError(f"meta.json not found in {model_dir}")
        self.model = load_model(model_dir / "model.keras")
        self.class_names = self.meta["class_names"]
        self.size = int(self.meta["image_size"])
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.threshold = float(confidence_threshold if confidence_threshold is not None
                               else self.meta.get("confidence_threshold", 0.6))
        self.model_name = self.meta["model_name"]
        self.gradcam_layer = GRADCAM_LAYERS[self.model_name]

    def preprocess(self, pil):
        return preprocess_pil(pil, self.size)

    def predict_array(self, arr_uint8: np.ndarray, calibrated=True) -> np.ndarray:
        logits = self.model.predict(arr_uint8.astype("float32"), verbose=0)
        return softmax(logits / (self.temperature if calibrated else 1.0), axis=1)

    def predict(self, pil: Image.Image, threshold=None) -> dict:
        thr = self.threshold if threshold is None else threshold
        val = assess_image(pil, min_side=64)
        arr = self.preprocess(pil)
        probs = self.predict_array(arr[None])[0]
        order = np.argsort(-probs)
        top, conf = int(order[0]), float(probs[order[0]])
        uncertain = conf < thr or not val["usable"] or val["image_type"] in ("uncertain", "unsuitable")
        reasons = []
        if conf < thr:
            reasons.append(f"top probability {conf:.2f} is below the confidence threshold {thr:.2f}")
        if val["image_type"] in ("uncertain", "unsuitable"):
            reasons.append(f"image suitability: {val['image_type']}")
        return {
            "predicted_class": self.class_names[top], "confidence": conf,
            "probabilities": {c: float(p) for c, p in zip(self.class_names, probs)},
            "top2": [(self.class_names[i], float(probs[i])) for i in order[:2]],
            "uncertain": bool(uncertain), "uncertainty_reasons": reasons, "threshold": thr,
            "validation": val, "model": self.model_name, "temperature": self.temperature,
            "note": "Calibrated softmax probabilities are NOT guaranteed correctness. " + DISCLAIMER,
        }

    def gradcam(self, pil: Image.Image, class_idx=None):
        from .gradcam import make_gradcam, overlay
        arr = self.preprocess(pil)
        cam, cls = make_gradcam(self.model, arr, self.gradcam_layer, class_idx)
        return overlay(arr, cam), cam, cls


def write_export(export_dir, model_name, model_path, class_names, size, temperature, threshold, extra=None):
    """Copy a final model + metadata into the export folder consumed by the Streamlit app."""
    import shutil
    d = Path(export_dir) / model_name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(model_path, d / "model.keras")
    meta = {"model_name": model_name, "class_names": class_names, "image_size": size, "temperature": temperature,
            "confidence_threshold": threshold, "disclaimer": DISCLAIMER}
    meta.update(extra or {})
    save_json(meta, d / "meta.json")
    return d


def available_models(export_dir):
    export_dir = Path(export_dir)
    if not export_dir.exists():
        return []
    return sorted(p.name for p in export_dir.iterdir() if (p / "model.keras").exists() and (p / "meta.json").exists())
