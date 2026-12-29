#!/usr/bin/env bash
set -euo pipefail

base=${QWEN4_HOME:-"$HOME/.local/opt/qwen4-agent"}
runtime="$base/runtime/cuda/llama-b13171"
weights="$base/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
table="$base/models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
projector="$base/models/vision/mmproj-Qwen4-35B-A3B-Q8_0.gguf"

for file in "$weights" "$table" "$projector"; do
    if [[ ! -s "$file" ]]; then
        printf 'Missing or empty model file: %s\n' "$file" >&2
        exit 1
    fi
done

cuda=${CUDA_LIB_DIR:-/usr/local/lib/ollama/cuda_v12}
export LD_LIBRARY_PATH="$runtime:$cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$runtime/llama-server" \
    --model "$weights" --ple "$table" --alias qwen4-35b-a3b-local \
    --mmproj "$projector" --no-mmproj-offload \
    --host 127.0.0.1 --port 11435 --jinja --parallel 1 \
    --ctx-size 131072 --threads 8 --threads-batch 8 --batch-size 1024 --ubatch-size 512 \
    --reasoning-format deepseek \
    --temp 1 --top-p 0.95 --top-k 20 --min-p 0 \
    --sleep-idle-seconds 900 \
    --flash-attn on --override-tensor per_layer_token_embd=CPU \
    --fit off --gpu-layers all --n-cpu-moe "${QWEN4_CPU_MOE_LAYERS:-5}" \
    --cache-type-k q8_0 --cache-type-v q8_0
