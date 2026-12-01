"""Dataset: koryakinp/chess-positions (Kaggle) -> chat samples for VLM SFT.

The old notebook loaded every image eagerly with PIL (80k open file handles), used the *test*
folder as training data, had no validation split, and picked a random instruction per sample.
Here: manifests of (path, fen), images opened lazily, a held-out val split carved from train,
the official test split untouched, one fixed prompt, and light augmentation so the model
does not overfit to perfectly clean 400x400 renders (phone screenshots are rescaled/JPEG'd).
"""
from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

from .fen import board_to_grid, label_from_filename

PROMPT = "Give the FEN piece placement of this chess board."
MAX_NEW_TOKENS = 96  # for both HF and GGUF; the longest saved answer is 64 characters


def build_manifests(raw_dir: Path, out_dir: Path, val_size: int = 2000, seed: int = 0) -> dict:
    """Scan the unzipped Kaggle archive and write train/val/test jsonl manifests."""
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    for split in splits:
        dirs = [d for d in raw_dir.rglob(split) if d.is_dir()]
        if not dirs:
            raise FileNotFoundError(f"no '{split}' folder under {raw_dir}")
        for p in sorted(dirs[0].glob("*.jpeg")):
            fen = label_from_filename(p.name)
            assert board_to_grid(fen) is not None, p
            splits[split].append({"image": str(p.resolve()), "fen": fen})
    rng = random.Random(seed)
    rng.shuffle(splits["train"])
    splits["val"] = splits["train"][:val_size]
    splits["train"] = splits["train"][val_size:]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {k: len(v) for k, v in splits.items()}


def build_paulprt_manifests(src: Path, out_dir: Path, write_images: bool = True, seed: int = 0) -> dict:
    """paulprt/chess-board-to-fen parquet files -> PNG files + train/val/test jsonl manifests.
    See scripts/prepare_paulprt.py for what is known of the original preparation."""
    import pyarrow.parquet as pq

    def rows(parquet: Path, folder: str, prefix: str = "", limit: int | None = None) -> list[dict]:
        img_dir, out = (out_dir / folder).resolve(), []
        img_dir.mkdir(parents=True, exist_ok=True)
        cols = ["fen", "phase"] + (["image"] if write_images else [])
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=256, columns=cols, use_threads=False):
            for r in batch.to_pylist():
                if limit is not None and len(out) >= limit:
                    return out
                path = img_dir / f"{prefix}{len(out):05d}.png"
                if write_images:
                    path.write_bytes(r["image"]["bytes"])
                fen = r["fen"].split()[0]  # piece placement only
                assert board_to_grid(fen) is not None, path
                out.append({"image": str(path), "fen": fen, "phase": r["phase"]})
        return out

    held_out = rows(src / "test-00000.parquet", "test_img", limit=3000)
    train = [r for s in range(4) for r in rows(src / f"train-{s:05d}.parquet", "train_img", f"{s}_")]
    random.Random(seed).shuffle(train)
    splits = {"train": train, "val": held_out[2000:], "test": held_out[:2000]}
    for name, rs in splits.items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    return {k: len(v) for k, v in splits.items()}


def read_manifest(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in open(path)]
    return rows[:limit] if limit else rows


def augment(img: Image.Image, rng: random.Random, border: bool = True) -> Image.Image:
    """Geometry-preserving augmentation only: the board must stay axis-aligned and fully visible
    (no flips/rotations, they would change the label). border=False keeps the board edge to edge, for
    models that cut it into 64 equal squares."""
    w, h = img.size
    # random rescale (phone screenshots come at all sizes)
    s = rng.uniform(0.5, 1.3)
    img = img.resize((max(64, int(w * s)), max(64, int(h * s))), Image.BICUBIC)
    # small margin / border around the board, like a cropped screenshot
    if rng.random() < 0.3 and border:
        pad = rng.randint(2, max(3, img.width // 12))
        bg = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad),
                       tuple(rng.randint(0, 255) for _ in range(3)))
        bg.paste(img, (pad, pad))
        img = bg
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(35, 90))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def resize_board(img: Image.Image, image_size: int | None) -> Image.Image:
    """First resize of every path (training, HF and GGUF evaluation, demo): square, bicubic."""
    return img.resize((image_size, image_size), Image.BICUBIC) if image_size else img


def to_messages(img: Image.Image, fen: str | None = None) -> list[dict]:
    """Image first, then the text (recommended order for Gemma/Qwen; the old notebook put the
    text first at training time but the image first at inference)."""
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": PROMPT}]}]
    if fen is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": fen}]})
    return msgs


class FenSFTDataset:
    """Map-style dataset, opens images lazily so 78k samples cost no RAM."""

    def __init__(self, rows: list[dict], augment_p: float = 0.0, image_size: int | None = None, seed: int = 0,
                 border: bool = True):
        self.rows, self.augment_p, self.image_size, self.border = rows, augment_p, image_size, border
        self.seed, self.rng, self._worker_seed = seed, random.Random(seed), None

    def _seed_worker(self) -> None:
        """Each DataLoader worker gets a copy of self.rng: without this, all of them draw the same
        augmentations. Done here because transformers' Trainer sets its own worker_init_fn. The
        worker's torch seed differs per worker and per epoch, and follows the training seed."""
        tud = sys.modules.get("torch.utils.data")  # always loaded inside a worker
        info = tud.get_worker_info() if tud else None
        if info is not None and info.seed != self._worker_seed:
            self._worker_seed = info.seed
            self.rng = random.Random(f"{self.seed}-{info.seed}")

    def __len__(self) -> int:
        return len(self.rows)

    def load_image(self, i: int, train: bool = True) -> Image.Image:
        self._seed_worker()
        img = Image.open(self.rows[i]["image"]).convert("RGB")
        if train and self.augment_p and self.rng.random() < self.augment_p:
            img = augment(img, self.rng, self.border)
        return resize_board(img, self.image_size)

    def __getitem__(self, i: int) -> dict:
        return {"messages": to_messages(self.load_image(i), self.rows[i]["fen"])}

    def to_hf(self):
        """Recent TRL only accepts a `datasets.Dataset`: wrap the manifest and build the chat
        samples (with augmentation) lazily, at access time, via `with_transform`."""
        from datasets import Dataset

        def transform(batch: dict) -> dict:
            return {"messages": [self[i]["messages"] for i in batch["idx"]]}

        return Dataset.from_dict({"idx": list(range(len(self)))}).with_transform(transform)
