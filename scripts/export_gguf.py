"""Merge the LoRA and export GGUF (text model + mmproj vision projector) for llama.cpp on Android.

Q4_K_M is the usual sweet spot for phones; Q8_0 is kept as a quality reference.
The vision tower goes to a separate mmproj file kept in f16 (it is small, and quantizing it is
what hurt Qwen2.5-VL before).
"""
import argparse
from pathlib import Path

from unsloth import FastVisionModel

ap = argparse.ArgumentParser()
ap.add_argument("lora_dir", type=Path)
ap.add_argument("--quants", nargs="+", default=["q4_k_m", "q8_0"])
a = ap.parse_args()

model, processor = FastVisionModel.from_pretrained(str(a.lora_dir), load_in_4bit=False)
out = a.lora_dir.parent / "gguf"
model.save_pretrained_merged(str(a.lora_dir.parent / "merged_16bit"), processor)
model.save_pretrained_gguf(str(out), processor, quantization_method=a.quants)
print("GGUF written to", out)
