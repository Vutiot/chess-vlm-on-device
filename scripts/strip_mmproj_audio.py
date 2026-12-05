"""Write a copy of a Gemma 4 mmproj GGUF without the audio encoder (vision only).

The Gemma 4 E2B mmproj holds both encoders: the audio one is 328 of the 557 MB of the Q8_0 file, and
llama.cpp loads it although Image2FEN never sends audio. Tensors and metadata of the vision encoder are
copied unchanged (same bytes); `clip.audio.*` keys, `a.*` and `mm.a.*` tensors are dropped and
`clip.has_audio_encoder` is set to false.

    PYTHONPATH=~/llama.cpp/gguf-py python scripts/strip_mmproj_audio.py in.gguf out.gguf
"""
import argparse
import sys
from pathlib import Path

from gguf import GGUFReader, GGUFValueType, GGUFWriter


def is_audio(name: str) -> bool:
    return name.startswith(("a.", "mm.a."))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.dst.exists():
        sys.exit(f"{a.dst} exists")
    r = GGUFReader(a.src)
    w = GGUFWriter(a.dst, arch=r.fields["general.architecture"].contents())
    for key, field in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("clip.audio."):
            continue
        vtype = field.types[0]
        if key == "clip.has_audio_encoder":
            w.add_bool(key, False)
        elif vtype == GGUFValueType.ARRAY:
            w.add_key_value(key, field.contents(), vtype, sub_type=field.types[-1])
        else:
            w.add_key_value(key, field.contents(), vtype)
    kept = [t for t in r.tensors if not is_audio(t.name)]
    for t in kept:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in kept:
        w.write_tensor_data(t.data)
    w.close()
    print(f"{a.dst}: {len(kept)} of {len(r.tensors)} tensors, {a.dst.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
