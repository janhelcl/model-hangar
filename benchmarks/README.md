# Inference benchmarks

The first two suites use [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) with warm-up enabled. They measure single-stream engine throughput. Each test has five timed repetitions.

| Suite | Prompt processing | Generation | Prefilled tokens before each test | Question |
| --- | --- | --- | --- | --- |
| [baseline](suites/baseline.json) | 512 and 4,096 tokens | 128 tokens | 0 | How fast is the model on a fresh context? |
| [context](suites/context.json) | 512 tokens | 128 tokens | 0, 2,048, 4,096 and 7,168 | How much does an existing conversation slow it down? |

**pp512** measures processing 512 new prompt tokens. **tg128** measures generating 128 tokens sequentially. The tests are independent. At depth 4,096, tg128 starts with 4,096 tokens already cached. A 4,096-token prompt processing test at depth zero measures the cost of filling that cache.

The runner shares inference flags across the server and benchmark. llama-bench sizes the context for each case. The server's context limit, port and parallel slots do not control the benchmark. Engine timings exclude model startup, tokenization, sampling and HTTP overhead. Measure time to first streamed token, concurrent request latency and end-to-end throughput separately if those become important.

## Make a comparison

1. Stop other inference processes. Keep the weights, hardware, driver, runtime build, suite and power limit fixed unless one of them is the experiment.
2. Run the baseline, change one setting in a separate profile and repeat. Use the context suite for KV cache or long-prompt changes.
3. Check actual GPU, backend, offload and model details in the logs and JSON. Investigate wide ranges by repeating in reverse order. Record failures or out-of-memory cases alongside wins.
4. Compare the median and range for matching test and depth. For a relative change compute `100 × (candidate / baseline − 1)`. Avoid an overall score that mixes prefill and generation.
5. Keep JSON under `runs/` local. Copy the relevant report rows into [results/](results/) after checking filenames and hardware metadata for private details.

## Run format

Each successful run writes a new JSON file with UTC time, profile and suite snapshots, weight basename and per-case llama-bench rows including build, backend and individual rates. The runner removes the directory from the model filename. It rejects missing cases, duplicate cases and invalid throughput samples. The report can be regenerated from these files without the GGUF or a GPU.

The filenames alone cannot establish that two artifacts are identical. For reproducible comparisons, record the upstream revision or checksums of all shards. A local run measures speed only. It makes no claim about model capability or the effect of quantization on answer quality.
