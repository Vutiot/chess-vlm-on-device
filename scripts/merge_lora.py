"""Merge a LoRA into its base model on CPU (fp16 safetensors), ready for llama.cpp convert_hf_to_gguf.py."""
import argparse, json, shutil, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from image2fen.revisions import pinned
ap = argparse.ArgumentParser(); ap.add_argument("lora_dir", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--dtype", default="float32")
a = ap.parse_args()
base = json.load(open(a.lora_dir / "adapter_config.json"))["base_model_name_or_path"]
base = base.replace("-unsloth-bnb-4bit", "").replace("-bnb-4bit", "")
print("base", base)
m = AutoModelForImageTextToText.from_pretrained(base, revision=pinned(base), torch_dtype=getattr(torch, a.dtype), device_map="cpu")
m = PeftModel.from_pretrained(m, str(a.lora_dir)).merge_and_unload()
m.to(torch.float16 if a.dtype == "float32" else getattr(torch, a.dtype)).save_pretrained(a.out, safe_serialization=True)
AutoProcessor.from_pretrained(base, revision=pinned(base)).save_pretrained(a.out)
# The base processor has the default image settings (SmolVLM: longest_edge 2048), and
# convert_hf_to_gguf.py copies them into the mmproj. Keep the ones used for training.
if (a.lora_dir / "processor_config.json").exists():
    shutil.copy(a.lora_dir / "processor_config.json", a.out / "processor_config.json")
print("merged ->", a.out)
