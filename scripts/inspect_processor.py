"""Print the image-token settings of a model's processor."""
import sys
from huggingface_hub import hf_hub_download
for f in ["processor_config.json", "preprocessor_config.json"]:
    try:
        print(f, open(hf_hub_download(sys.argv[1], f)).read()[:1500])
    except Exception as e:
        print(f, "ERR", type(e).__name__)
