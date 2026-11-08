# How this repo works

Reproduction of [PagedAttention (Kwon et al., SOSP '23)](https://arxiv.org/abs/2309.06180) on a
single RTX 5060 Ti, used as a testbed for comparing **request scheduling and preemption
policies** under a fixed KV memory budget. Model quality is irrelevant here: weights are
random, sampling is greedy, and every measurement is about memory and time.

Diagram sources live in `docs/diagrams/*.d2`. Re-render with
`d2 docs/diagrams/engine_step.d2 docs/diagrams/engine_step.svg`.

## Setup

The environment is pixi-managed and declared entirely in `pyproject.toml` under
`[tool.pixi.*]`. There must be no `pixi.toml` in the repo root: pixi prefers it over
`pyproject.toml` and would silently resolve an empty environment.

```bash
pixi install
pixi run check-env          # torch sees sm_120, SDPA runs, nvcc present
pixi run test               # 18 tests
pixi run demo               # single-batch paged generation, throughput
pixi run bench-scheduling   # policy x KV budget sweep -> results/*.csv
```

Torch comes from the `cu134` wheel index, not conda-forge, because those wheels ship
`sm_120` kernels for Blackwell. `cuda-nvcc` and `cuda-cudart-dev` are pinned to the same
CUDA minor (13.4) as the wheels so `torch.utils.cpp_extension` does not flag a version
mismatch when compiling custom kernels. `[tool.pixi.system-requirements] cuda = "13.0"`
is the minimum driver CUDA the environment demands.

## Layout

![module layout](diagrams/module_layout.svg)

Dependencies run one way: the engine drives the model and the allocator, the model calls
the attention functions, and the attention functions address the cache. Nothing in
`kv_cache/` or `kernels/` knows that a scheduler exists.

## KV cache: `kv_cache/`

![kv cache addressing](diagrams/kv_cache_addressing.svg)

`BlockAllocator` is a fixed pool of `num_blocks` blocks holding `block_size` tokens each,
handed out from a stack so the most recently freed block is reused first. `BlockTable` is
one sequence's logical-to-physical mapping; it grows by one block only when its tokens
cross a block boundary, so a sequence wastes at most `block_size - 1` token slots in its
last block and never reserves for its maximum length.

`PagedKVCache` holds the whole KV budget as two dense tensors per layer, shaped
`(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`, plus flat
`(num_layers, num_blocks * block_size, ...)` views over the same storage. All access is by
slot index through `index_copy_` and `index_select`, which is what lets one sequence's
tokens live in physically scattered blocks.

Two properties the rest of the system depends on:

- **`append_tokens` is atomic.** It checks pool capacity before mutating anything, so a
  failed growth leaves the sequence intact and raises `OutOfBlocksError`. The scheduler
  turns that into a preemption instead of an error.
- **`build_slot_table` pads with slot 0** and returns a boolean validity mask. Padded reads
  are harmless because the mask removes them before the softmax.

## Attention: `kernels/paged_attention.py`

![attention paths](diagrams/attention_paths.svg)

Three pure-PyTorch functions. `dense_attention` is the reference on contiguous tensors;
the two paged functions are what the model actually calls, and they are the correctness
baseline a Triton kernel would be tested against.

Grouped-query attention is handled by folding query heads into a group dimension per
key/value head (`skgd,smkd->skgm`), never by materializing cached data twice. Scores are
accumulated in float32 regardless of cache dtype.

Decode needs no causal mask: every query is the newest token of its sequence and may read
its entire context, so only the padding mask applies. Prefill does need one, and
`past_length` shifts it so a chunk starting partway through a sequence masks against the
right keys.

## Model: `model/transformer.py`

`PagedTransformer` is a Llama-shaped decoder (RMSNorm, rotary embeddings, GQA, SwiGLU)
whose **only** KV storage is the cache passed into `forward`. Projection names match the
public checkpoints' state dicts, so real weights can be loaded without touching the code.

Two call shapes, both over a flat token dimension with no padded batch dimension:

| | `PrefillInput` | `DecodeInput` |
|---|---|---|
| tokens | one sequence's chunk | one token per sequence |
| query shape | `(query_length, heads, head_dim)` | `(num_sequences, heads, head_dim)` |
| addressing | `slot_indices` over the whole context, `past_length` | `write_slots`, `slot_table`, `valid_mask` |

Rotary embeddings are indexed by **absolute** position, not by offset within the batch,
which is what allows one decode step to mix sequences at different lengths.

`forward` returns normalized hidden states and `compute_logits` is separate, so a prefill
of thousands of tokens need not materialize a vocabulary-sized row for every token it just
cached.

## Engine: `engine/`

![engine step](diagrams/engine_step.svg)

One `step()` is one iteration: admit what the policy allows and the pool can hold, then
decode exactly one token for every running request. Admission stops at the first request
that does not fit rather than skipping ahead, so a large prompt is not starved by smaller
ones behind it.

Preemption is **computed, not caught**. Only sequences whose context is exactly
block-aligned need a new block this step, so `preempt_until_step_fits` sums that demand,
frees victims until it is satisfiable, and only then appends — which keeps the batched
append atomic. If a single running request still cannot grow, the pool is too small for the
workload and the engine raises rather than looping.

![request lifecycle](diagrams/request_lifecycle.svg)

The cache invariant is the reason preemption is cheap: blocks hold
`prompt_token_ids + generated_token_ids[:-1]`, and the newest sampled token is pending,
written only on the step that feeds it back in. Preemption is therefore `block_table.free()`
with nothing saved, and re-admission re-prefills `cached_token_ids()` — exactly the
recomputed work the policy comparison measures. Recovery is always recompute; swapping KV
blocks to host memory is not implemented.

Timing is recorded as a step index per generated token plus wall-clock step boundaries, so
`collect_request_metrics` can report queue delay and time to first token in both steps and
milliseconds, alongside mean and p99 inter-token latency.

## Policies: `engine/policies.py`

A `SchedulingPolicy` is three fields: the waiting-queue order, the victim rule, and whether
the engine admits mid-flight.

| policy | queue order | victim | admits |
|---|---|---|---|
| `continuous-fcfs-lcfs` | arrival | most recently admitted | continuously |
| `continuous-fcfs-longest` | arrival | longest context | continuously |
| `continuous-sjf-lcfs` | prompt length | most recently admitted | continuously |
| `static-fcfs` | arrival | most recently admitted | only when the batch drains |

Last-come-first-served is vLLM's rule: the newest sequence has the least work to redo.
Longest-context frees the most blocks per preemption but pays the largest recompute bill.
`static-fcfs` is the baseline that makes continuous batching's gain visible; preemption can
still fire within a static batch, since sequences grow after admission.

## Benchmarks and tests

`benchmarks/bench_scheduling.py` replays one seeded workload (12 requests, prompts 128-512
tokens, 48 new tokens each, arrivals staggered 3 steps apart) across 4 pool sizes x 4
policies on the TinyLlama-1.1B shape. The cache is allocated once at the largest sweep
point and reused, with smaller allocators leaving the tail blocks unused, so the sweep does
not reallocate gigabytes per configuration. It writes `results/scheduling_runs.csv` (one
row per configuration) and `results/scheduling_requests.csv` (one row per request).

Current numbers, generated tokens per second:

| KV budget | `fcfs-lcfs` | `fcfs-longest` | `sjf-lcfs` | `static-fcfs` |
|---|---|---|---|---|
| 16 MiB (48 blocks) | 148 | 159 | 162 | 147 |
| 33 MiB (96 blocks) | 313 | 293 | 306 | 267 |
| 66 MiB (192 blocks) | 431 | 428 | 432 | 346 |
| 132 MiB (384 blocks) | 436 | 437 | 437 | 346 |

Continuous batching is ~26% faster than static once memory stops binding, and leaves the
pool fuller because it backfills finished slots. Under pressure the policies separate on
**recomputed tokens, not preemption count**: at 16 MiB, `fcfs-lcfs` preempted 9 times for
2320 recomputed tokens while `sjf-lcfs` preempted 5 times for 881.

Two caveats these numbers carry: at 48 and 96 blocks the mean running batch is 1.7 and 3.7,
so those rows are pool-bound rather than policy-bound, and the policy ordering is not
monotonic across pool sizes. One seed, 12 requests — multiple seeds are needed before
claiming an ordering.

The 18 tests cover: allocator accounting and atomic failure; cache write/gather round-trips
through scattered blocks; paged decode against `dense_attention` on a partially filled
block; a mixed-length decode batch matching each sequence run alone; incremental decode and
chunked prefill both reproducing a single full prefill; and, for the engine, that a tight
pool which provably preempts produces byte-identical output to a roomy pool that does not.

## Not implemented

- **Swap to host memory.** Preemption recovery is recompute only.
- **Prefix sharing / copy-on-write.** `BlockAllocator` has no reference counts; adding them
  is the prerequisite.
- **Custom kernels.** Attention is the PyTorch gather path at roughly 10 ms per decode step,
  so absolute throughput is kernel-bound. Policy comparisons hold the kernel constant, but
  no absolute number here should be read as a hardware limit.
