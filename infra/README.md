# Inference machines

[rtx3090](rtx3090.json) describes the target GPU. Keep machine IDs stable and use generic names. The runner records the hardware and backend fields returned by llama-bench alongside the intended target. Compare them before publishing a result.

## Linux / CUDA

Use an existing [llama.cpp](https://github.com/ggml-org/llama.cpp) installation or build both tools from the same checkout. With Git, CMake, a C++ compiler, CUDA toolkit and a compatible NVIDIA driver installed, run outside this repository.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
# For a repeat run, check out the commit recorded in the previous result.
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4 --target llama-server llama-bench
export PATH="$PWD/build/bin:$PATH"
llama-server --version
llama-bench --list-devices
```

Before a comparison, check that the intended GPU is available. Record CPU, RAM capacity, driver version and power limit. Keep unrelated workloads idle. Use the second command in another terminal for sampled memory and power observations.

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,power.limit --format=csv
nvidia-smi --query-gpu=memory.used,power.draw,temperature.gpu --format=csv -l 1
```

These are device-wide samples and may miss brief peaks. Avoid putting hostnames, serial numbers, IP addresses, tokens or local paths into checked-in configs.

[Build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) · [Server arguments](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
