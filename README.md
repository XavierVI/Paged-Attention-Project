# Paged Attention Class Project
This repository reproduces memory fragmentation results from PagedAttention ([Kwon et al., SOSP '23](https://arxiv.org/abs/2309.06180)). , using our own Llama-style transformer. The goal is to **measure** the tradeoffs: what paging buys in memory, and what it costs in kernel latency.


## Environment Setup
The environment is managed by [pixi](https://pixi.prefix.dev/latest/).

```bash
pixi install                # install dependencies
pixi run check-env          # torch sees sm_120, SDPA runs, nvcc present
pixi run test               # 18 tests
pixi run demo               # single-batch paged generation, throughput
pixi run bench-scheduling   # policy x KV budget sweep -> results/*.csv
```

Torch comes from the `cu134` wheel index, because those wheels ship `sm_120` kernels for Blackwell. `cuda-nvcc` and `cuda-cudart-dev` are pinned to the same CUDA minor (13.4) as the wheels so `torch.utils.cpp_extension` does not flag a version mismatch when compiling custom kernels. `[tool.pixi.system-requirements] cuda = "13.0"` is the minimum driver CUDA the environment demands.


## Reproducing Results
The results in the final report can be reproduced using the following commands. The first command fetches ShareGPT and Alpaca.

```bash
pixi run bash scripts/fetch_traces.sh
pixi run python scripts/run_experiment.py --database results/results_a.duckdb --datasets sharegpt --rates 4 16 --max-batch-sizes 512 --requests 512
pixi run python scripts/run_experiment.py --database results/results_b.duckdb --datasets alpaca --rates 32 128 --max-batch-sizes 512 --requests 2048

```

The figures are generated in `analysis/report.ipynb`. Be sure to set the database path in the first cell. The relative paths to the data used to generate the figures in the final report are `"../results/exp_05_a.duckdb"` and `"../results/exp_05_b.duckdb"`. The first contains the experimental data for ShareGPT and the later for Alpaca. This data has also been committed to the repo.


## Repository Layout
The repository is laid out as the following.

```
src/paged_attn/
  model/      transformers (RMSNorm, RoPE, SwiGLU, GQA) + configs
  kv_cache/   allocators and block tables
  kernels/    reference / contiguous / paged decode attention (Triton, maybe CUDA)
  bench/      timing (CUDA events, percentiles) and memory helpers
benchmarks/   one script per experiment, writes CSV to results/
scripts/      env checks, plotting
tests/        correctness: kernels vs reference, model vs HF logits
```

See [archtecture.md](./docs/architecture.md) for more information.


## Models
This project uses custom transformers with a similar shape as Llama models. Both models are decoder-only LMs with [grouped-query attention (GQA)](https://machinelearningmastery.com/a-gentle-introduction-to-multi-head-attention-and-grouped-query-attention/). Each forward pass on these models is takes roughly 22 KiB to 32 KiB of memory in the KV cache. This is computed as `KV bytes per token = 2 × L × G × d × b`, where `L` is the number of layers, `G` is the number of KV heads, `d` is the head dimension, `b` is the number of bytes per number (such as 2 for FP16).

| model | weights (fp16) | KV cache memory / token |
|---|---|---|
| TinyLlama-1.1B | ~2.2 GB | 22 KiB |
| Llama-3.2-1B | ~2.5 GB | 32 KiB |

The models only have random weights and are never trained. Real weights (via safetensors) are only for checking correctness against HuggingFace.


## Experiments
See [experiments documentation](./docs/experiments.md).
