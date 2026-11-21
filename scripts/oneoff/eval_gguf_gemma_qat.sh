#!/bin/bash
cd ~/Projects/Image2FEN; G=outputs/gemma4-e2b-qat-fen_20261120-1742/gguf
nice ~/venvs/image2fen/bin/python scripts/eval_gguf.py $G/gemma4-e2b-qat-fen-q4_0.gguf $G/mmproj-gemma4-e2b-qat-fen-q8_0.gguf --n 50   --template configs/gemma4_nothink.jinja --extra "--image-min-tokens 256 --image-max-tokens 256" --out logs/gguf_gemma_qat_q4_0_val50.jsonl > logs/gguf_gemma_qat_q4_0_val50.log 2>&1
