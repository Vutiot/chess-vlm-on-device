"""Pinned Hugging Face Hub revisions of the base models (commit SHAs from the VM's Hub cache)."""
from __future__ import annotations

import sys
from pathlib import Path

REVISIONS = {
    # The cache holds two revisions. The snapshot dates and the chat template saved next to the
    # adapters show that the 2026-11-09 runs (test, paulprt, GGUF) used 7e3e67ed, pinned here, and the
    # 2026-11-20 runs used d039ab0d4b9311b617e8ffec1d06c8464364aeb3. Same weights and image processor;
    # only the chat template differs, for string contents, which we never use: same prompts.
    "HuggingFaceTB/SmolVLM-256M-Instruct": "7e3e67edbbed1bf9888184d9df282b700a323964",
    "unsloth/gemma-4-E2B-it": "d36bdd3855c82a6a1a23f7c459b749f5724ae75d",
    "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit": "0ae102ac289cc3f17500a607ad817849778b8ba7",
    "unsloth/gemma-4-E2B-it-qat-q4_0-unquantized": "13139d07f4cc4b6a2585ea6ab9fde6063281ae14",
    "unsloth/Qwen3.5-0.8B": "23c69c53358a07516b5827588b3fdb12ae78fd65",
}

# With load_in_4bit, Unsloth swaps these for their pre-quantized repo and then drops `revision`.
# Asking for that repo directly loads the same weights and keeps the pin.
UNSLOTH_4BIT = {"unsloth/gemma-4-E2B-it": "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"}


def pinned(model: str) -> str | None:
    """Revision of a Hub id. None for a local path, or (with a warning) for an unpinned Hub id.

    Unsloth ignores it for the base model of a LoRA directory: that base is loaded unpinned.
    """
    rev = REVISIONS.get(str(model))
    if rev is None and not Path(model).exists():
        print(f"warning: no pinned revision for {model}", file=sys.stderr)
    return rev


def unsloth_model(model: str, load_in_4bit: bool) -> dict:
    """model_name / revision arguments for Unsloth's from_pretrained."""
    name = UNSLOTH_4BIT.get(str(model), str(model)) if load_in_4bit else str(model)
    return {"model_name": name, "revision": pinned(name)}
