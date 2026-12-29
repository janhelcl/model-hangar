# Reviewed results

No local measurements have been published yet.

Add one Markdown file per comparison, for example `YYYY-MM-DD-qwen4-3090-kv-cache.md`. Link it here and update the deployment status in the main README once verified.

## Comparison template

- **Question** — What changed and what stayed fixed?
- **Weights** — Model, GGUF quant, upstream revision or shard checksums.
- **Machine** — GPU, VRAM, CPU, RAM, driver, power limit and competing load.
- **Runtime** — llama.cpp build, backend, actual offload and cache settings.
- **Method** — Repository revision, deployment IDs, suite and any deviations.
- **Measurements** — Paste the relevant rows from `python3 scripts/hangar.py report benchmarks/runs/*.json`. Include observed VRAM and power if measured, with sampling interval.
- **Decision** — Which profile should be used for which workload? Include failures, trade-offs and what remains untested.
