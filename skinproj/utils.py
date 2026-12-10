"""Shared helpers: seeding, JSON IO, hashing, verification checks, environment capture."""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

import numpy as np


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int, deterministic_ops: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        if deterministic_ops:
            tf.config.experimental.enable_op_determinism()
    except ImportError:
        pass


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def normalize_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


PACKAGES = ["tensorflow", "keras", "numpy", "pandas", "scikit-learn", "scipy", "opencv-python-headless",
            "opencv-python", "Pillow", "matplotlib", "seaborn", "PyYAML", "streamlit", "kaggle", "tqdm"]


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def save_environment(path, cfg=None):
    info = {"python": sys.version, "platform": platform.platform(), "packages": package_versions()}
    try:
        import tensorflow as tf
        info["gpus"] = [g.name for g in tf.config.list_physical_devices("GPU")]
    except ImportError:
        info["gpus"] = []
    if cfg is not None:
        info["config"] = cfg
    save_json(info, path)
    return info


class VerificationError(RuntimeError):
    pass


class Checks:
    """Collects automatic verification results. A failed *critical* check raises: no silent continuation."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.items = []
        if self.path and self.path.exists():
            self.items = load_json(self.path, [])

    def add(self, name, passed, detail="", critical=True):
        item = {"name": name, "passed": bool(passed), "critical": bool(critical), "detail": str(detail),
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.items = [i for i in self.items if i["name"] != name] + [item]
        status = "PASS" if passed else ("FAIL" if critical else "WARN")
        log(f"CHECK [{status}] {name} {detail}")
        if self.path:
            save_json(self.items, self.path)
        if not passed and critical:
            raise VerificationError(f"Verification failed: {name} - {detail}")
        return bool(passed)

    def table(self):
        import pandas as pd
        return pd.DataFrame(self.items)
