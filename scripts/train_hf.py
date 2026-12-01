"""Same fine-tune as train.py but WITHOUT Unsloth (plain transformers + PEFT + bitsandbytes + TRL),
to measure what Unsloth buys in speed / memory. Same data, prompt, LoRA rank, LR schedule, batch, eval."""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import torch, yaml
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer
from image2fen.data import FenSFTDataset, read_manifest
from image2fen.infer import evaluate
from image2fen.revisions import pinned

ap = argparse.ArgumentParser()
ap.add_argument("config", type=Path); ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs"); ap.add_argument("--limit", type=int)
ap.add_argument("--max-steps", type=int, default=-1); ap.add_argument("--eval-steps", type=int, default=0)
ap.add_argument("--eval-n", type=int, default=200)
ap.add_argument("--gen-eval-n", type=int, help="override eval_samples (generation eval at the end)")
ap.add_argument("--full", action="store_true", help="full fine-tune (no LoRA, fp32 master weights)")
ap.add_argument("--unfreeze-last", type=int, help="non-quantized partial FT for big models: train vision + last N text layers (fp32), rest frozen in fp16, per-layer embeddings on CPU")
ap.add_argument("--resume", type=Path, help="checkpoint dir to resume from (reuses its run dir)")
ap.add_argument("--lr", type=float, help="override LR (full FT needs a much lower LR than LoRA)")
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
run = f"{cfg['run_name']}-hf{'-full' if a.full else ''}{a.unfreeze_last if a.unfreeze_last is not None else ''}_{datetime.now():%Y%m%d-%H%M}"; out = a.resume.parent if a.resume else a.out_dir / run; out.mkdir(parents=True, exist_ok=True)
model_id = cfg["model"]; rev = pinned(model_id)
if a.unfreeze_last is not None: a.full = True
bf16 = False  # Gemma: NaN under fp16 autocast; bf16 autocast unsupported on Turing (CC 7.5) -> plain fp32
fp16 = "gemma" not in model_id.lower() and not bf16          # Turing: no bf16; Gemma refuses fp16 -> fp32 (as Unsloth did)
dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                       bnb_4bit_compute_dtype=dtype) if cfg["load_in_4bit"] and a.unfreeze_last is None else None
dmap = {"": 0}
if a.unfreeze_last is not None:  # 2.3B per-layer embedding table + audio do not fit next to the trainable weights
    from accelerate import infer_auto_device_map, init_empty_weights
    from transformers import AutoConfig
    with init_empty_weights(): _m = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(model_id, revision=rev))
    dmap = {n: 0 for n, _ in _m.named_children()}; dmap = {}
    for n, c in _m.model.named_children():
        if n == "language_model":
            for n2, _ in c.named_children():
                dmap[f"model.language_model.{n2}"] = "cpu" if n2 == "embed_tokens_per_layer" else 0
        else:
            dmap[f"model.{n}"] = "cpu" if "audio" in n else 0
    dmap["lm_head"] = 0; del _m
model = AutoModelForImageTextToText.from_pretrained(model_id, revision=rev, quantization_config=q, dtype=dtype, device_map=dmap)
if a.unfreeze_last is not None:  # keep the 4.4 GiB per-layer table on CPU for real (accelerate would page it to the GPU)
    from accelerate.hooks import remove_hook_from_module
    _e = model.model.language_model.embed_tokens_per_layer; remove_hook_from_module(_e); _e.to("cpu")
    _f = _e.forward; _e.forward = lambda ids, *x, **k: _f(ids.to("cpu"), *x, **k).to("cuda:0")
proc = AutoProcessor.from_pretrained(model_id, revision=rev)
if cfg.get("max_soft_tokens") and hasattr(proc, "image_processor"):
    proc.image_processor.max_soft_tokens = cfg["max_soft_tokens"]
for k, v in (cfg.get("image_processor") or {}).items():
    setattr(proc.image_processor, k, v)
if q: model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
else: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
# Same modules as Unsloth (attention + MLP of language and vision towers), not the projector / lm_head.
targets = r".*(language_model|text_model|vision_model|vision_tower).*\.(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|fc1|fc2)"
import re
# Keep only real Linear layers: Gemma 4 vision wraps them in Gemma4ClippableLinear (-> "<name>.linear"),
# which PEFT can't target directly.
targets = [n for n, mod in model.named_modules()
           if re.fullmatch(targets + r"(\.linear)?", n) and isinstance(mod, torch.nn.Linear)]
print("LoRA targets:", len(targets))
if a.full:
    assert not q, "full fine-tune needs load_in_4bit: false"
    if a.unfreeze_last is None:
        model = model.float()  # fp32 master weights, fp16 autocast
    else:
        model.requires_grad_(False)
        lm = model.model.language_model
        for mod in [model.model.vision_tower, model.model.embed_vision, *lm.layers[-a.unfreeze_last:]]:
            mod.float().requires_grad_(True)
        print("trainable_M", sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6)
else:
  model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0,
                                         bias="none", target_modules=targets, task_type="CAUSAL_LM"))
print("trainable", sum(p.numel() for p in model.parameters() if p.requires_grad))

img_tok = getattr(proc, "image_token", None)
img_ids = {i for i in [proc.tokenizer.convert_tokens_to_ids(img_tok) if img_tok else None,
                       getattr(model.config, "image_token_id", None), getattr(model.config, "image_token_index", None)] if i is not None}
def collate(batch):
    msgs = [b["messages"] for b in batch]
    enc = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", padding=True)
    lab = enc["input_ids"].clone(); lab[enc["attention_mask"] == 0] = -100
    for i in img_ids: lab[lab == i] = -100
    enc["labels"] = lab
    return enc

train_ds = FenSFTDataset(read_manifest(a.data_dir / "train.jsonl", a.limit), augment_p=cfg["augment_p"], image_size=cfg["image_size"])
val_ds = FenSFTDataset(read_manifest(a.data_dir / "val.jsonl"), image_size=cfg["image_size"])

import math
_steps = a.max_steps if a.max_steps > 0 else math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["grad_accum"])) * cfg["epochs"]
warm = math.ceil(0.03 * _steps)  # = warmup_ratio 0.03 (TRL 1.x dropped warmup_ratio; Unsloth re-adds it)

class Timer(TrainerCallback):  # wall-clock per log line, eval time excluded from nothing (same as Unsloth runs)
    t0 = None
    def on_train_begin(self, args, state, *a_, **k):
        prev = [float(e["wall_s"]) for e in state.log_history if "wall_s" in e]  # keep the clock across a resume
        self.t0 = time.time() - (prev[-1] if prev else 0)
    def on_log(self, args, state, control, logs=None, **k): logs["wall_s"] = round(time.time() - self.t0, 1)

trainer = SFTTrainer(model=model, processing_class=proc, data_collator=collate, train_dataset=train_ds.to_hf(),
    eval_dataset=FenSFTDataset(val_ds.rows[:a.eval_n], image_size=cfg["image_size"]).to_hf() if a.eval_steps else None,
    callbacks=[Timer()],
    args=SFTConfig(output_dir=str(out), run_name=run, per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"], max_steps=a.max_steps,
        learning_rate=a.lr or cfg["lr"], lr_scheduler_type="cosine", warmup_steps=warm, weight_decay=0.01, optim="adamw_8bit",
        fp16=fp16, bf16=bf16, logging_steps=10, save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=2,
        eval_strategy="steps" if a.eval_steps else "no", eval_steps=a.eval_steps or None, eval_on_start=bool(a.eval_steps) and not a.resume,
        per_device_eval_batch_size=cfg["batch_size"], report_to="none", seed=3407, dataloader_num_workers=4,
        gradient_checkpointing=False, remove_unused_columns=False, dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True}, max_length=cfg["max_seq_length"]))
trainer.train(resume_from_checkpoint=str(a.resume) if a.resume else None)
print("peak_mem_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
sd = out / ("full" if a.full else "lora"); model.save_pretrained(sd); proc.save_pretrained(sd)
model.eval()
res = evaluate(model, proc, val_ds, a.gen_eval_n or cfg["eval_samples"], out / "val_preds.jsonl")
print("val", res); json.dump(res, open(out / "val_metrics.json", "w"), indent=2)
