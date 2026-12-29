# Qwen4-35B-A3B

[Model metadata](model.json) · [Upstream GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [3090 deployment](../../deployments/qwen4-3090.json)

The starting workload is single-user text inference. Set `QWEN4_GGUF` to the local file. The deployment leaves the quantization open so you can test the weights already on disk. Record the exact filename, source revision and quantization in each published result. Keep separate paths and profiles for variants you want to compare regularly.

## Placement on a 24 GiB GPU

The candidate profile requests up to 99 GPU layers and places the matching `per_layer_token_embd` tensor on the CPU. The intent is to keep the large lookup table in system memory and leave GPU space for the active layers and KV cache. The GGUF stays on local storage. With memory mapping, cold pages can still cause disk reads.

Start with an 8,192-token server context and one active slot. Check the runtime log for the matched tensor, actual layers offloaded and CUDA buffer sizes. A different quant or runtime build can change the fit. If memory is tight, try a lower GPU layer count in a separate profile. Leave room for the desktop and any other GPU processes.

This baseline omits the vision projector and speculative decoding. Give either feature its own deployment and measure it with a workload that exercises it. Plain text throughput cannot tell you the cost of processing an image.
