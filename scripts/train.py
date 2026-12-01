"""QLoRA/LoRA fine-tune of a small VLM for chess board image -> FEN (Unsloth + TRL).

Rewrite of the old qwen_finetuning notebook. Main fixes:
- no hard-coded W&B key (set WANDB_API_KEY in the env, or --report-to none)
- trains on the train split (the notebook pointed at test/), keeps a val split for eval
- images opened lazily, one fixed prompt, image before text, greedy decoding for eval
- epochs instead of max_steps=8000 (= 64k samples, < 1 epoch of the 80k train set)
- real metrics: exact-match board, per-square accuracy, invalid-FEN rate
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from unsloth import FastVisionModel, is_bf16_supported  # noqa: E402  (must be imported before transformers/trl)
from unsloth.trainer import UnslothVisionDataCollator  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from image2fen.data import FenSFTDataset, read_manifest  # noqa: E402
from image2fen.infer import evaluate  # noqa: E402
from image2fen.revisions import unsloth_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", type=Path)
ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
ap.add_argument("--limit", type=int, default=None, help="use only N train samples (smoke test)")
ap.add_argument("--max-steps", type=int, default=-1)
ap.add_argument("--report-to", default="none", help="wandb | tensorboard | none")
ap.add_argument("--eval-steps", type=int, default=0, help="if >0, compute val loss every N steps")
ap.add_argument("--eval-n", type=int, default=200, help="val images used for the periodic val loss")
ap.add_argument("--baseline-only", action="store_true", help="evaluate the base model and exit")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))

run = f"{cfg['run_name']}_{datetime.now():%Y%m%d-%H%M}"
out = a.out_dir / run
out.mkdir(parents=True, exist_ok=True)

model, processor = FastVisionModel.from_pretrained(
    **unsloth_model(cfg["model"], cfg["load_in_4bit"]), load_in_4bit=cfg["load_in_4bit"], use_gradient_checkpointing="unsloth",
)

if cfg.get("max_soft_tokens") and hasattr(processor, "image_processor"):
    # Gemma 4 visual-token budget (70/140/280/560/1120). Fewer tokens = faster prefill on the phone.
    processor.image_processor.max_soft_tokens = cfg["max_soft_tokens"]
for k, v in (cfg.get("image_processor") or {}).items():  # e.g. SmolVLM tiling
    setattr(processor.image_processor, k, v)

train_ds = FenSFTDataset(read_manifest(a.data_dir / "train.jsonl", a.limit),
                         augment_p=cfg["augment_p"], image_size=cfg["image_size"])
val_ds = FenSFTDataset(read_manifest(a.data_dir / "val.jsonl"), image_size=cfg["image_size"])

if a.baseline_only:
    FastVisionModel.for_inference(model)
    res = evaluate(model, processor, val_ds, cfg["eval_samples"], out / "val_preds_base.jsonl")
    print("baseline", res)
    json.dump(res, open(out / "baseline.json", "w"), indent=2)
    sys.exit()

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=cfg["finetune_vision_layers"],
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0, bias="none",
    random_state=3407,
)

FastVisionModel.for_training(model)
trainer = SFTTrainer(
    model=model,
    processing_class=processor,
    data_collator=UnslothVisionDataCollator(model, processor),
    train_dataset=train_ds.to_hf(),
    eval_dataset=(FenSFTDataset(val_ds.rows[:a.eval_n], image_size=cfg["image_size"]).to_hf()
                  if a.eval_steps else None),
    args=SFTConfig(
        output_dir=str(out),
        run_name=run,
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=cfg["epochs"],
        max_steps=a.max_steps,
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        optim="adamw_8bit",
        bf16=is_bf16_supported(),   # Quadro RTX (Turing) has no bf16 -> fp16
        fp16=not is_bf16_supported(),
        logging_steps=10,
        eval_strategy="steps" if a.eval_steps else "no",
        eval_steps=a.eval_steps or None,
        eval_on_start=bool(a.eval_steps),
        per_device_eval_batch_size=cfg["batch_size"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        save_total_limit=3,
        report_to=a.report_to,
        seed=3407,
        dataloader_num_workers=4,
        # required for vision SFT with Unsloth's collator
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=cfg["max_seq_length"],
    ),
)
trainer.train(resume_from_checkpoint=any(out.glob("checkpoint-*")) or None)
import torch  # noqa: E402
print("peak_mem_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
if a.max_steps > 0 and a.max_steps < 50:  # short run (memory measurement / smoke test): skip saving + eval
    sys.exit()

model.save_pretrained(out / "lora")
processor.save_pretrained(out / "lora")

FastVisionModel.for_inference(model)
res = evaluate(model, processor, val_ds, cfg["eval_samples"], out / "val_preds.jsonl")
print("val", res)
json.dump(res, open(out / "val_metrics.json", "w"), indent=2)
