# model-hangar
Personal infrastructure for local AI inference. Model configurations, deployment scripts, benchmarks and experiments

Each deployment lives under `provider/[generation/]model/`. Keep weights,
runtime binaries and personal settings outside the repository.

- [Qwen 4 35B-A3B](qwen/4/35b-a3b/) — llama.cpp and Qwen Code on an RTX 3090, with vision and a 128K context window.
