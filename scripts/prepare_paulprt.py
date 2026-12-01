"""Extract paulprt/chess-board-to-fen (parquet) and write train/val/test manifests.

The original preparation code was not kept. This script was rebuilt from the parquet files and the
manifests used for the runs:
- test and val: same rows in the same order (rows 0-1999 and 2000-2999 of the official test file);
- train: same 56,144 rows, but NOT in the same order (the original shuffle could not be recovered),
  so a new training run does not see the samples in the original order.
Images are the parquet bytes, unchanged.

Needs train-00000..00003.parquet and test-00000.parquet in --data-dir, named as on the original VM.
They are not downloaded: get them from the dataset page (listed as CC BY-NC, check its license first).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image2fen.data import build_paulprt_manifests  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=Path.home() / "data/paulprt", help="folder with the parquet files")
ap.add_argument("--out-dir", type=Path, help="where to write images and manifests (default: --data-dir)")
ap.add_argument("--manifests-only", action="store_true", help="do not write the images")
ap.add_argument("--force", action="store_true", help="overwrite existing manifests")
a = ap.parse_args()
out = a.out_dir or a.data_dir
existing = [p for p in (out / f"{s}.jsonl" for s in ("train", "val", "test")) if p.exists()]
if existing and not a.force:
    sys.exit(f"{existing[0]} already exists, use --force to overwrite or --out-dir")
print(build_paulprt_manifests(a.data_dir, out, write_images=not a.manifests_only))
