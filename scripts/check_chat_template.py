"""Check that a model's processor turns our messages into inputs (no model weights downloaded)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image
from transformers import AutoProcessor
from image2fen.data import to_messages
from image2fen.revisions import pinned

p = AutoProcessor.from_pretrained(sys.argv[1], revision=pinned(sys.argv[1]))
if len(sys.argv) > 2:
    p.image_processor.size = {"longest_edge": int(sys.argv[2])}
img = Image.new("RGB", (512, 512), "white")
x = p.apply_chat_template(to_messages(img), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
print({k: tuple(v.shape) for k, v in x.items() if hasattr(v, "shape")})
print(p.decode(x["input_ids"][0])[-200:])
