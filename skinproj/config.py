"""Configuration loading and project paths."""
import copy
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path=None, overrides=None) -> dict:
    path = Path(path or os.environ.get("SKIN_CONFIG", DEFAULT_CONFIG))
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return deep_update(cfg, overrides or {})


class Paths:
    """All project locations. `root` is persistent (Drive); `work` is fast local disk."""

    def __init__(self, cfg: dict):
        self.root = Path(cfg["paths"]["drive_root"])
        self.work = Path(cfg["paths"]["work_root"])
        self.raw_zips = self.root / "raw_zips"
        self.extracted = self.work / "extracted"
        self.artifacts = self.root / "artifacts"
        self.manifests = self.artifacts / "manifests"
        self.reports = self.artifacts / "reports"
        self.figures = self.artifacts / "figures"
        self.models = self.artifacts / "models"
        self.export = self.artifacts / "export"
        self.review = self.artifacts / "review"
        self.cache_local = self.work / "cache"
        self.cache_drive = self.artifacts / "cache"

    def ensure(self):
        for p in [self.root, self.work, self.raw_zips, self.extracted, self.artifacts, self.manifests,
                  self.reports, self.figures, self.models, self.export, self.review,
                  self.cache_local, self.cache_drive]:
            p.mkdir(parents=True, exist_ok=True)
        return self

    def cache_file(self, size: int) -> Path:
        return self.cache_local / f"images_{size}.npy"

    @property
    def master_csv(self) -> Path:
        return self.manifests / "master_manifest.csv"
