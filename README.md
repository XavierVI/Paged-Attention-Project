# paged-attn

Reproducing PagedAttention ([Kwon et al., SOSP '23](https://arxiv.org/abs/2309.06180)) from scratch on a single RTX 5060 Ti (16 GB, Blackwell sm_120, ~448 GB/s), using our own Llama-style transformer. The goal is to **measure** the tradeoffs: what paging buys in memory, and what it costs in kernel latency.

## Setup

```bash
pixi install
pixi run check-env   # confirms torch sees sm_120, SDPA runs, nvcc present
pixi run test
```

Stack: Python 3.12, torch (cu134 wheels, which include sm_120), Triton, conda-forge `cuda-nvcc` 13.4 for custom kernels. On a machine without the NVIDIA driver, `CONDA_OVERRIDE_CUDA=13.4 pixi install` gets past the virtual-package check.

## Layout

```
src/paged_attn/
  model/      our transformer (RMSNorm, RoPE, SwiGLU, GQA) + configs
  kv_cache/   contiguous baseline vs block-table paged cache, block allocator
  kernels/    reference / contiguous / paged decode attention (Triton, maybe CUDA)
  bench/      timing (CUDA events, percentiles) and memory helpers
benchmarks/   one script per experiment, writes CSV to results/
scripts/      env checks, plotting
tests/        correctness: kernels vs reference, model vs HF logits
```

## Models

Llama-shaped, small enough to leave real KV headroom on 16 GB (see `model/config.py`):

| model | weights (fp16) | KV / token |
|---|---|---|
| TinyLlama-1.1B | ~2.2 GB | 22 KiB |
| Llama-3.2-1B | ~2.5 GB | 32 KiB |

Random weights are fine for perf numbers. Real weights (via safetensors) are only for checking correctness against HF.

## Experiments

Each one maps to a claim in the paper.

| # | Question | What we measure | Paper ref |
|---|---|---|---|
| 1 | How much KV memory does contiguous max-length reservation waste? | % of allocated KV bytes holding real tokens; split into reserved / internal / external fragmentation, on a synthetic length distribution | Fig 2 |
| 2 | What does indirection cost at the kernel level? | Paged vs contiguous decode attention latency over context length × batch × block size; achieved GB/s as a fraction of 448 GB/s peak | Fig 18a |
| 3 | Which block size is best? | Kernel latency vs fragmentation vs end-to-end throughput for block sizes 1–256 | Fig 18b |
| 4 | Does it translate to throughput? | Max concurrent batch and tokens/s at a fixed KV memory budget, with continuous batching | Evaluation (throughput) |
| 5 | How much does sharing save? | KV memory with copy-on-write blocks for parallel sampling / beam search vs no sharing | Evaluation (sampling / beam search) |
| 6 | (stretch) Swap vs recompute on preemption | Latency of each path vs block size | Fig 19 |

Decode attention is memory-bound, so for #2 the main metric is effective bandwidth (`bytes of KV read / kernel time`) rather than FLOPs.

## Build order

1. Transformer + contiguous KV cache, logits match HF.
2. Block allocator + block tables, paged cache with a pure-PyTorch gather (correctness only).
3. Paged decode kernel in Triton, tested against the reference → experiments 1–3.
4. Scheduler with continuous batching + CoW → experiments 4–5.
