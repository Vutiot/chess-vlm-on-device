"""Merge a LoRA into its base by hand (W += alpha/r * B @ A), for adapters PEFT can't reload
(e.g. Unsloth adapters on Gemma 4 vision Gemma4ClippableLinear wrappers -> target is <name>.linear.weight)."""
import argparse, json, shutil, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor
from image2fen.revisions import pinned
ap = argparse.ArgumentParser(); ap.add_argument("lora_dir", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--dtype", default="bfloat16"); a = ap.parse_args()
cfg = json.load(open(a.lora_dir / "adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
assert not cfg.get("use_rslora") and not cfg.get("use_dora")
base = cfg["base_model_name_or_path"].replace("-unsloth-bnb-4bit", "").replace("-bnb-4bit", "")
m = AutoModelForImageTextToText.from_pretrained(base, revision=pinned(base), dtype=getattr(torch, a.dtype), device_map="cpu")
params = dict(m.named_parameters())
f = safe_open(a.lora_dir / "adapter_model.safetensors", "pt"); n = 0
with torch.no_grad():
    for k in f.keys():
        if ".lora_A." not in k: continue
        mod = k.split(".lora_A.")[0].removeprefix("base_model.model.")
        tgt = next((t for t in (mod + ".weight", mod + ".linear.weight") if t in params), None)
        assert tgt, f"no target for {mod}"
        A, B = f.get_tensor(k).float(), f.get_tensor(k.replace(".lora_A.", ".lora_B.")).float()
        W = params[tgt]; W.copy_((W.float() + scale * (B @ A)).to(W.dtype)); n += 1
print("merged", n, "LoRA pairs from", base)
m.save_pretrained(a.out, safe_serialization=True); AutoProcessor.from_pretrained(base, revision=pinned(base)).save_pretrained(a.out)
# The base processor has the default image settings (SmolVLM: longest_edge 2048), and
# convert_hf_to_gguf.py copies them into the mmproj. Keep the ones used for training.
if (a.lora_dir / "processor_config.json").exists():
    shutil.copy(a.lora_dir / "processor_config.json", a.out / "processor_config.json")
