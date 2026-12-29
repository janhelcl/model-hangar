# Qwen 4 35B-A3B

This profile runs one local Qwen Code session on an RTX 3090 (24 GB) with
64 GB of system RAM. The GPU uses a Q8 KV cache. The CPU handles the vision
projector, the per-layer embedding table and five layers of MoE experts.
The server sleeps after 15 idle minutes, so the next request can take longer.

## Files

Use [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)
for Ubuntu x64 with CUDA 12.8. The launcher expects this layout under
`~/.local/opt/qwen4-agent` (override with `QWEN4_HOME`).

```text
runtime/cuda/llama-b13171/llama-server
models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
models/vision/mmproj-Qwen4-35B-A3B-Q8_0.gguf
```

The [Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
supplies the main weights and the separate Q8 embedding table passed to
`--ple`. Keep the Q8 vision projector from the local deployment separately.
Its SHA-256 is `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491`.

## Run

On the original PC, `qwen4` starts the existing user service and opens
Qwen Code. To run this checkout directly, use a free port 11435 and run
the following from this folder. Set `CUDA_LIB_DIR` if your CUDA 12 libraries
live outside `/usr/local/lib/ollama/cuda_v12`.

```bash
./serve.sh
```

From another terminal, check the loopback API.

```bash
curl -fsS http://127.0.0.1:11435/health
curl -fsS http://127.0.0.1:11435/v1/models
```

## Qwen Code

[settings.json](settings.json) targets Qwen Code 0.29.10 with image input,
131,072 context tokens and up to 16,384 output tokens per request.
For a separate profile, run these commands from this folder. The key is
a placeholder for the local OpenAI-compatible endpoint.

```bash
export QWEN_HOME="$HOME/.config/model-hangar/qwen4-35b-a3b"
export QWEN4_LOCAL_API_KEY=local
mkdir -p "$QWEN_HOME"
cp -n settings.json "$QWEN_HOME/settings.json"
npx --yes @qwen-code/qwen-code@0.29.10
```

If GPU memory is tight, try `QWEN4_CPU_MOE_LAYERS=6 ./serve.sh`.
If you change `--ctx-size`, update `contextWindowSize` in the active client
profile too.
