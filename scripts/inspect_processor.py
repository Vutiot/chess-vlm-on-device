"""Print the image-token settings of a model's processor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from huggingface_hub import hf_hub_download
from image2fen.revisions import pinned
for f in ["processor_config.json", "preprocessor_config.json"]:
    try:
        print(f, open(hf_hub_download(sys.argv[1], f, revision=pinned(sys.argv[1]))).read()[:1500])
    except Exception as e:
        print(f, "ERR", type(e).__name__)
