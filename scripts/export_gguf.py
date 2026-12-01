"""Merge the LoRA and export GGUF (text model + mmproj vision projector) for llama.cpp on Android.

Target: llama.cpp on a smartphone (not tested on a phone so far). Q4_K_M is the smaller option; Q8_0 is
kept as a reference. The vision part goes to a separate mmproj file. The results in results/README.md
use a Q8_0 mmproj; f16 was not evaluated. The original-Gemma GGUF files in those results come from
scripts/oneoff/gguf_gemma_compare.sh (llama.cpp's convert_hf_to_gguf.py), not from this script.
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
