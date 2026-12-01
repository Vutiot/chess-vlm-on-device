"""Greedy FEN generation + evaluation loop (shared by train.py and evaluate.py)."""
from __future__ import annotations

import json
import time

import torch
from tqdm import tqdm

from .data import MAX_NEW_TOKENS, FenSFTDataset, to_messages
from .fen import extract_board, score
from .revisions import unsloth_model


def load_for_eval(model: str, cfg: dict, load_in_4bit: bool = False):
    """Load a Hub model or a LoRA directory with Unsloth and the image settings of a training config."""
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(**unsloth_model(model, load_in_4bit), load_in_4bit=load_in_4bit)
    for k, v in (cfg.get("image_processor") or {}).items():
        setattr(processor.image_processor, k, v)
    if cfg.get("max_soft_tokens"):
        processor.image_processor.max_soft_tokens = cfg["max_soft_tokens"]
    FastVisionModel.for_inference(model)
    return model, processor


@torch.inference_mode()
def predict(model, processor, image, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    inputs = processor.apply_chat_template(
        to_messages(image), add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    # Greedy: the old notebook sampled with temperature=1.5 / min_p=0.1, which is meant for
    # creative chat and randomly corrupts a deterministic transcription like a FEN.
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(model, processor, ds: FenSFTDataset, n: int | None = None, log_path=None) -> dict:
    n = min(n or len(ds), len(ds))
    tot = {"exact": 0.0, "squares": 0.0, "valid": 0.0}
    t0 = time.time()
    f = open(log_path, "w") if log_path else None
    for i in tqdm(range(n), desc="eval"):
        pred = predict(model, processor, ds.load_image(i, train=False))
        s = score(pred, ds.rows[i]["fen"])
        for k in tot:
            tot[k] += s[k]
        if f:
            f.write(json.dumps({"image": ds.rows[i]["image"], "target": ds.rows[i]["fen"],
                                "pred": extract_board(pred), "raw": pred, **s}) + "\n")
    if f:
        f.close()
    res = {k: v / n for k, v in tot.items()}
    res.update(n=n, sec_per_image=(time.time() - t0) / n)
    return res
