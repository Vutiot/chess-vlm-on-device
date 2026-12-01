"""Teacher-forced loss on the val split (no augmentation) for a base model and LoRA checkpoints.
Usage: eval_loss.py CONFIG RUN_DIR [--n 500] -> prints one JSON line per checkpoint (step 0 = base)."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml
from unsloth import FastVisionModel, is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTConfig, SFTTrainer
from image2fen.data import FenSFTDataset, read_manifest
from image2fen.revisions import unsloth_model

ap = argparse.ArgumentParser()
ap.add_argument("config", type=Path); ap.add_argument("run_dir", type=Path)
ap.add_argument("--data-dir", type=Path, default=Path.home() / "data/image2fen")
ap.add_argument("--n", type=int, default=500); ap.add_argument("--split", default="val")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
ds = FenSFTDataset(read_manifest(a.data_dir / f"{a.split}.jsonl", a.n), image_size=cfg["image_size"]).to_hf()
cks = [(0, cfg["model"])] + sorted((int(p.name.split("-")[1]), str(p)) for p in a.run_dir.glob("checkpoint-*"))
for step, path in cks:
    model, proc = FastVisionModel.from_pretrained(**unsloth_model(path, cfg["load_in_4bit"]), load_in_4bit=cfg["load_in_4bit"])
    if cfg.get("max_soft_tokens") and hasattr(proc, "image_processor"):
        proc.image_processor.max_soft_tokens = cfg["max_soft_tokens"]
    for k, v in (cfg.get("image_processor") or {}).items():
        setattr(proc.image_processor, k, v)
    FastVisionModel.for_training(model)
    tr = SFTTrainer(model=model, processing_class=proc, data_collator=UnslothVisionDataCollator(model, proc),
                    train_dataset=ds, eval_dataset=ds, args=SFTConfig(output_dir="/tmp/_evl", per_device_eval_batch_size=cfg["batch_size"],
                    bf16=is_bf16_supported(), fp16=not is_bf16_supported(), report_to="none", remove_unused_columns=False,
                    dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=cfg["max_seq_length"]))
    r = tr.evaluate()
    print("EVAL", json.dumps({"step": step, "split": a.split, "n": a.n, "eval_loss": r["eval_loss"]}), flush=True)
    del tr, model
    import torch, gc; gc.collect(); torch.cuda.empty_cache()
