"""Kaggle authentication and verified dataset download (zip cached on Drive, extracted to local disk)."""
import os
import zipfile
from pathlib import Path

from .discovery import IMG_EXT
from .utils import load_json, log, save_json


def setup_kaggle_auth() -> str:
    """Authenticate with, in order: env vars, Colab secrets (KAGGLE_USERNAME / KAGGLE_KEY), existing
    ~/.kaggle/kaggle.json, or an interactive kaggle.json upload in Colab. Returns the method used."""
    kdir = Path.home() / ".kaggle"
    kjson = kdir / "kaggle.json"
    method = None
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        method = "environment variables"
    else:
        try:
            from google.colab import userdata  # type: ignore
            u, k = userdata.get("KAGGLE_USERNAME"), userdata.get("KAGGLE_KEY")
            if u and k:
                os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = u, k
                method = "Colab secrets"
        except Exception:
            pass
    if method is None and kjson.exists():
        method = "existing ~/.kaggle/kaggle.json"
    if method is None:
        try:
            from google.colab import files  # type: ignore
            log("Upload your kaggle.json (Kaggle > Settings > API > Create New Token)")
            up = files.upload()
            if "kaggle.json" in up:
                kdir.mkdir(exist_ok=True)
                kjson.write_bytes(up["kaggle.json"])
                method = "uploaded kaggle.json"
        except Exception:
            pass
    if method is None:
        raise RuntimeError("No Kaggle credentials found. Add Colab secrets KAGGLE_USERNAME and KAGGLE_KEY, "
                           "or set the env vars, or provide ~/.kaggle/kaggle.json.")
    if "KAGGLE_USERNAME" in os.environ and not kjson.exists():
        import json
        kdir.mkdir(exist_ok=True)
        kjson.write_text(json.dumps({"username": os.environ["KAGGLE_USERNAME"], "key": os.environ["KAGGLE_KEY"]}))
    if kjson.exists():
        os.chmod(kjson, 0o600)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()          # raises if the credentials are rejected
    log(f"Kaggle authentication OK ({method})")
    return method


def count_images(root: Path) -> int:
    return sum(1 for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


def download_dataset(slug: str, zip_dir: Path, extract_dir: Path) -> dict:
    """Download (once) -> verify zip -> extract (once). Marker file prevents repeat downloads."""
    zip_dir, extract_dir = Path(zip_dir), Path(extract_dir)
    marker = extract_dir / ".download_ok.json"
    info = load_json(marker)
    if info and info.get("n_images", 0) > 0:
        log(f"{slug}: already extracted ({info['n_images']} images) - skipping")
        return info
    zip_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    zpath = zip_dir / (slug.split("/")[1] + ".zip")
    if not (zpath.exists() and zipfile.is_zipfile(zpath)):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        log(f"Downloading {slug} ...")
        api.dataset_download_files(slug, path=str(zip_dir), unzip=False, quiet=False)
    if not zipfile.is_zipfile(zpath):
        raise RuntimeError(f"Downloaded file for {slug} is not a valid zip: {zpath}")
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt member in {zpath}: {bad}")
        z.extractall(extract_dir)
    n = count_images(extract_dir)
    if n == 0:
        raise RuntimeError(f"{slug}: extraction produced no images")
    info = {"slug": slug, "zip": str(zpath), "zip_bytes": zpath.stat().st_size, "n_images": n}
    save_json(info, marker)
    log(f"{slug}: {n} images extracted")
    return info
