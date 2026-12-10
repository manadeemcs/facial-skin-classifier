"""Dataset exploration, structure inspection and label extraction (folder labels or YOLO-style label files)."""
import os
from pathlib import Path

import pandas as pd
import yaml

from .utils import log, normalize_label

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
GENERIC_DIRS = {"train", "training", "test", "testing", "val", "valid", "validation", "images", "image", "imgs",
                "data", "dataset", "datasets", "all", "raw", "labels", "input", "output"}
SPLIT_NAMES = {"train": "train", "training": "train", "val": "valid", "valid": "valid", "validation": "valid",
               "test": "test", "testing": "test"}


def scan_images(root):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if Path(fn).suffix.lower() in IMG_EXT and not fn.startswith("._"):
                out.append(os.path.join(dp, fn))
    return sorted(out)


def describe_structure(root, max_depth=3, max_children=20) -> str:
    """Textual tree with image counts per directory, to inspect dataset layout before trusting any labels."""
    root = Path(root)
    lines = []

    def walk(d: Path, depth):
        try:
            subs = sorted([p for p in d.iterdir() if p.is_dir()])
        except OSError:
            return
        n_here = sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
        n_all = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
        lines.append(f"{'  ' * depth}{d.name}/  (images here: {n_here}, recursive: {n_all})")
        if depth >= max_depth:
            return
        for s in subs[:max_children]:
            walk(s, depth + 1)
        if len(subs) > max_children:
            lines.append(f"{'  ' * (depth + 1)}... {len(subs) - max_children} more folders")

    walk(root, 0)
    others = sorted({p.suffix.lower() for p in root.rglob('*') if p.is_file() and p.suffix.lower() not in IMG_EXT})
    lines.append(f"non-image file types present: {others}")
    return "\n".join(lines)


def _yolo_names(root: Path):
    for y in list(root.rglob("data.yaml")) + list(root.rglob("*.yaml")):
        try:
            d = yaml.safe_load(open(y))
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            names = d["names"]
            if isinstance(names, dict):
                return {int(k): v for k, v in names.items()}
            return {i: n for i, n in enumerate(names)}
    return None


def _label_file_for(p: Path):
    if p.parent.name.lower() in ("images", "image"):
        cand = p.parent.parent / "labels" / (p.stem + ".txt")
        if cand.exists():
            return cand
    cand = p.with_suffix(".txt")
    return cand if cand.exists() else None


def discover(root, dataset_name: str) -> pd.DataFrame:
    """One row per image. Labels from folder names, or from YOLO .txt files when the dataset is annotated that way.
    `labelset` holds the normalised label(s); more than one entry means the image carries several conditions."""
    root = Path(root)
    paths = scan_images(root)
    if not paths:
        raise RuntimeError(f"{dataset_name}: no images found under {root}")
    names = _yolo_names(root)
    label_files = {p: _label_file_for(Path(p)) for p in paths} if names else {}
    yolo_mode = bool(names) and sum(v is not None for v in label_files.values()) >= 0.5 * len(paths)
    rows = []
    for p in paths:
        pp = Path(p)
        rel = pp.relative_to(root)
        parts_low = [x.lower() for x in rel.parts[:-1]]
        split_hint = next((SPLIT_NAMES[x] for x in parts_low if x in SPLIT_NAMES), "")
        if yolo_mode:
            lf = label_files.get(p)
            ids = set()
            if lf is not None:
                for line in open(lf).read().splitlines():
                    tok = line.split()
                    if tok:
                        try:
                            ids.add(int(float(tok[0])))
                        except ValueError:
                            pass
            labelset = sorted({normalize_label(names.get(i, f"class{i}")) for i in ids})
            src = "yolo"
        else:
            lab = None
            for d in reversed(rel.parts[:-1]):
                if normalize_label(d) not in {normalize_label(g) for g in GENERIC_DIRS} and d != root.name:
                    lab = d
                    break
            labelset = [normalize_label(lab)] if lab else []
            src = "folder"
        rows.append({"dataset": dataset_name, "path": p, "rel_path": str(rel), "split_hint": split_hint,
                     "labelset": "|".join(labelset), "n_labels": len(labelset), "label_source": src})
    df = pd.DataFrame(rows)
    log(f"{dataset_name}: {len(df)} images, label source={'yolo' if yolo_mode else 'folder'}, "
        f"{df['labelset'].nunique()} distinct label sets")
    return df


def map_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach `mapped_class`, `map_status`, `ext_target`. Nothing is dropped silently: every row gets a status."""
    df = df.copy()
    df["mapped_class"] = ""
    df["ext_target"] = ""
    df["map_status"] = ""
    clear_labels = {normalize_label(x) for x in cfg["clear_source_labels"]}
    cmap = {normalize_label(k): v for k, v in cfg["label_maps"]["conditions"].items()}
    emap = {normalize_label(k): (v or {}).get("target") for k, v in cfg["external_mapping"].items()}
    for i, r in df.iterrows():
        labs = r["labelset"].split("|") if r["labelset"] else []
        if r["dataset"] == "conditions":
            if not labs:
                df.at[i, "map_status"] = "no_label"
            elif len(labs) > 1:
                df.at[i, "map_status"] = "multi_label"
            elif labs[0] in cmap:
                df.at[i, "mapped_class"], df.at[i, "map_status"] = cmap[labs[0]], "ok"
            else:
                df.at[i, "map_status"] = f"unmapped_label:{labs[0]}"
        elif r["dataset"] == "skintype":
            if len(labs) == 1 and labs[0] in clear_labels:
                df.at[i, "map_status"] = "clear_candidate"      # NOT yet Clear Skin: needs verification
            else:
                df.at[i, "map_status"] = f"not_clear_source:{r['labelset']}"
        elif r["dataset"] == "external":
            if not labs:
                df.at[i, "map_status"] = "no_label"
            elif len(labs) > 1:
                df.at[i, "map_status"] = "multi_label"
            elif labs[0] in emap:
                df.at[i, "ext_target"] = emap[labs[0]] or ""
                df.at[i, "map_status"] = "ok" if emap[labs[0]] else "ext_unmapped_by_policy"
            else:
                df.at[i, "map_status"] = f"unmapped_label:{labs[0]}"
    return df


def label_audit(df: pd.DataFrame, cfg: dict) -> dict:
    """Single-label verification: how many images carry several labels, which labels are unmapped, class counts."""
    out = {}
    for ds, g in df.groupby("dataset"):
        n = len(g)
        multi = int((g["n_labels"] > 1).sum())
        out[ds] = {
            "n_images": n,
            "label_counts": g["labelset"].value_counts().to_dict(),
            "map_status_counts": g["map_status"].value_counts().to_dict(),
            "n_multi_label": multi,
            "multi_label_fraction": multi / max(n, 1),
            "multilabel_recommended": (multi / max(n, 1)) > cfg["qc"]["multilabel_warn_fraction"],
            "unmapped": sorted({s for s in g["map_status"] if s.startswith("unmapped_label")}),
        }
    return out
