"""Download koryakinp/chess-positions from Kaggle and write train/val/test manifests.

Needs ~/.kaggle/kaggle.json. The old notebook downloaded to '~/dataset/' (quoted, so a literal
'~' folder) and then unzipped './dataset/...' which never existed.
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image2fen.data import build_manifests  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data", type=Path)
ap.add_argument("--val-size", default=2000, type=int)
a = ap.parse_args()

raw = a.data_dir / "raw"
raw.mkdir(parents=True, exist_ok=True)
for z in raw.glob("*.zip"):  # e.g. copied from Google Drive with rclone
    if not any(raw.rglob("*.jpeg")):
        zipfile.ZipFile(z).extractall(raw)
if not any(raw.rglob("*.jpeg")):
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files("koryakinp/chess-positions", path=str(raw), quiet=False)
    for z in raw.glob("*.zip"):
        zipfile.ZipFile(z).extractall(raw)
        z.unlink()

print(build_manifests(raw, a.data_dir, val_size=a.val_size))
