# Model Hangar

Personal infrastructure for local AI inference. Model configurations, deployment scripts, benchmarks and experiments.

The unit of comparison is a **deployment**. It pairs a model with a machine and a set of runtime settings. Run the same suite against two deployments to isolate the effect of a change, such as moving a tensor to RAM or switching KV cache precision.

## Deployments

| Profile | Model | Machine | Runtime | Status |
| --- | --- | --- | --- | --- |
| [qwen4-3090](deployments/qwen4-3090.json) | [Qwen4-35B-A3B](models/qwen4-35b-a3b/) | [RTX 3090 · 24 GiB](infra/rtx3090.json) | llama.cpp · CUDA | Candidate, awaiting a local run |

[Benchmark protocol](benchmarks/) · [Reviewed results](benchmarks/results/) · [Machine setup](infra/)

## First run

Use Python 3.10+ and a recent CUDA build of llama.cpp that supports your GGUF. The Python runner uses the standard library. Run these commands from the repo root.

```bash
python3 scripts/hangar.py check
python3 scripts/hangar.py serve qwen4-3090 --dry-run
python3 scripts/hangar.py bench qwen4-3090 --dry-run
```

Set the path to a local GGUF. For a split model use the first shard and keep the others alongside it. To persist the path, copy [.env.example](.env.example) to `.env`, edit it and run `source .env` in your shell.

```bash
export QWEN4_GGUF="$HOME/models/your-model.gguf"  # replace with your file
python3 scripts/hangar.py serve qwen4-3090
```

The foreground server listens on [localhost:8080](http://127.0.0.1:8080). Use `http://127.0.0.1:8080/v1` and model ID `qwen4-3090` in an OpenAI-compatible client. Check the startup log for actual tensor placement and memory usage. Stop the server with Ctrl+C before benchmarking so both processes don't compete for VRAM.

```bash
python3 scripts/hangar.py bench qwen4-3090
python3 scripts/hangar.py bench qwen4-3090 --suite context
python3 scripts/hangar.py report benchmarks/runs/*.json
```

Each benchmark prints a Markdown table and saves a timestamped JSON file locally. Compare prompt processing and generation separately. **No measured results yet.**

## Where things go

| Path | Owns | When to change it |
| --- | --- | --- |
| [models/](models/) | One folder per model with a model card, source and weights variable | Adding a model or documenting a quant |
| [infra/](infra/) | Hardware targets and runtime setup | Adding a second machine or GPU |
| [deployments/](deployments/) | Named combinations of model, machine, inference settings and server options | Trying different offload, cache, batch or serving settings |
| [scripts/](scripts/) | Shared launch, benchmark and reporting code | Adding runtime support or a new operation |
| [benchmarks/suites/](benchmarks/suites/) | Workloads shared across deployments | Adding a new measurement scenario |
| `benchmarks/runs/` | Local, generated JSON with settings and individual samples | Created by the runner, ignored by Git |
| [benchmarks/results/](benchmarks/results/) | Reviewed results and conclusions | Recording a comparison worth keeping |

For a first experiment, copy `deployments/qwen4-3090.json` to `deployments/qwen4-3090-k8.json`, change only `cache_k` to `q8_0`, then run the context suite against both using the same weights and build. Check memory and long-context generation speed. Cache precision can affect output quality, which these tests leave unmeasured.

To add a model, copy the existing model folder, change the metadata and variable, then point a new deployment at its folder name. Remove model-specific tensor overrides unless they apply. Run `python3 scripts/hangar.py check` and `python3 -m unittest discover -s tests -v` before committing.

The [MIT license](LICENSE) covers this repo. Model weights remain subject to their own licenses.
