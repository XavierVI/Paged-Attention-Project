# Architecture
Diagrams can be found in `docs/diagrams/*.d2`, and rendered with `d2 docs/diagrams/engine_step.d2 docs/diagrams/engine_step.svg`.


## Layout
![module layout](diagrams/module_layout.svg)

The engine orchastrates running the model and the allocator. The model itself calls the attention functions, and the attention functions address the cache.


## KV cache: `kv_cache/`

![kv cache addressing](diagrams/kv_cache_addressing.svg)

The KV cache is composed of an allocator and a block table. The block allocator uses fixed sized allocations, while the contiguous allocators use contiguous allocations.


`PagedKVCache` holds the whole KV cache budget as two dense tensors per layer. The shape of these tensors is `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`, plus flat `(num_layers, num_blocks * block_size, ...)` views over the same storage. All access is by slot index through `index_copy_` and `index_select`, which is what lets one sequence's tokens live in physically scattered blocks.

Two properties the rest of the system depends on:
- **`append_tokens` is atomic.** It checks pool capacity before mutating anything, so a failed growth leaves the sequence intact and raises `OutOfBlocksError`. The scheduler turns that into a preemption instead of an error.
- **`build_slot_table` pads with slot 0** and returns a boolean validity mask. Padded reads are harmless because the mask removes them before the softmax.


## Attention: `kernels/paged_attention.py`

![attention paths](diagrams/attention_paths.svg)

Three pure-PyTorch functions. `dense_attention` is the reference on contiguous tensors; the two paged functions are what the model actually calls, and they are the correctness baseline a Triton kernel would be tested against.

Grouped-query attention is handled by folding query heads into a group dimension per key/value head (`skgd,smkd->skgm`), never by materializing cached data twice. Scores are accumulated in float32 regardless of cache dtype.

Decode needs no causal mask: every query is the newest token of its sequence and may read its entire context, so only the padding mask applies. Prefill does need one, and `past_length` shifts it so a chunk starting partway through a sequence masks against the right keys.

## Model: `model/transformer.py`

`PagedTransformer` is a Llama-shaped decoder (RMSNorm, rotary embeddings, GQA, SwiGLU) whose **only** KV storage is the cache passed into `forward`. Projection names match the public checkpoints' state dicts, so real weights can be loaded.

The models contain two different calls, both of which are over a flat token dimension with no padded batch dimension:

| | `PrefillInput` | `DecodeInput` |
|---|---|---|
| tokens | one sequence's chunk | one token per sequence |
| query shape | `(query_length, heads, head_dim)` | `(num_sequences, heads, head_dim)` |
| addressing | `slot_indices` over the whole context, `past_length` | `write_slots`, `slot_table`, `valid_mask` |

Rotary embeddings are indexed by absolute position, which is what allows one decode step to mix sequences at different lengths.


## Engine: `engine/`

![engine step](diagrams/engine_step.svg)

One `step()` is one iteration: admit what the policy allows and the KV cache can hold, then decode exactly one token for every running request. Admission stops at the first request that does not fit rather than skipping ahead, so a large prompt is not starved by smaller ones behind it.

Preemption is computed, so only sequences whose context is exactly block-aligned need a new block this step, so `preempt_until_step_fits` sums that demand, frees victims until it is satisfiable, and only then appends — which keeps the batched append atomic. If a single running request still cannot grow, the pool is too small for the workload and the engine raises rather than looping.

![request lifecycle](diagrams/request_lifecycle.svg)

The cache invariant is the reason preemption is cheap: blocks hold `prompt_token_ids + generated_token_ids[:-1]`, and the newest sampled token is pending, written only on the step that feeds it back in. Preemption is therefore `block_table.free()` with nothing saved, and re-admission re-prefills `cached_token_ids()` — exactly the recomputed work the policy comparison measures. Recovery is always recompute; swapping KV blocks to host memory is not implemented.

Arrivals are open loop and measured in seconds, not steps: a request becomes admissible once wall-clock time reaches its `arrival_time`, and an engine with nothing running sleeps until the next arrival rather than spinning. Offered load is therefore identical in real time across configurations that run at different speeds, which is the precondition for comparing their latencies at all. Every generated token is timestamped, so `collect_request_metrics` reports queue delay, time to first token, mean and p99 inter-token latency, and end-to-end time, all in milliseconds.


## Policies: `engine/policies.py`

A `SchedulingPolicy` is three fields: the waiting-queue order, the victim rule, and whether
the engine admits mid-flight.

| policy | queue order | victim | admits |
|---|---|---|---|
| `continuous-fcfs-lcfs` | arrival | most recently admitted | continuously |
| `continuous-fcfs-longest` | arrival | longest context | continuously |
| `continuous-shortest-prompt-lcfs` | prompt length | most recently admitted | continuously |
| `static-fcfs` | arrival | most recently admitted | only when the batch drains |

Shortest-prompt-first orders by KV footprint, not by service time: decode dominates occupancy (one step per generated token against one step for the whole prefill), and true shortest-job-first would need the output length, which no scheduler knows in advance. It orders total work correctly in this sweep only because every request shares the same `max_new_tokens`.

Last-come-first-served is vLLM's rule: the newest sequence has the least work to redo. Longest-context frees the most blocks per preemption but pays the largest recompute bill. `static-fcfs` is the baseline that makes continuous batching's gain visible; preemption can still fire within a static batch, since sequences grow after admission.


## Workload: `scripts/preprocess_trace.py`

The benchmark replays request *lengths* from a real conversation trace. The text is never needed — the model has random weights and generates random token identifiers — so the only thing a dataset contributes is the joint distribution of prompt and output lengths, which is what drives KV footprint, preemption, and queueing.

Preprocessing runs once and writes a small CSV that is committed; the multi-hundred-megabyte source file is gitignored and never touched at benchmark time:

```bash
python scripts/preprocess_trace.py sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json \
    data/sharegpt_lengths.csv --tokenizer TinyLlama/TinyLlama-1.1B-Chat-v1.0
python scripts/preprocess_trace.py alpaca data/train-*.parquet data/alpaca_lengths.csv \
    --tokenizer TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

ShareGPT is sampled the way the paper and vLLM's own benchmark sample it: the first human turn is the prompt, the first assistant reply is the output. Its tail is the reason to use it over anything synthetic — prompt median 31 tokens, p90 699, p99 2983 — and that spread in KV footprint is what makes victim selection a real decision.

**The committed length tables were built with a Qwen2.5 tokenizer that happened to be cached locally, not TinyLlama's.** Token counts from a 151k-vocab BPE run roughly 10-15% below a 32k SentencePiece vocabulary, so regenerate both CSVs with the command above before quoting any number as TinyLlama's.

## Benchmarks and tests

`benchmarks/bench_scheduling.py` sweeps 3 pool sizes x 4 policies x 3 seeds. Each run replays 16 requests whose lengths are drawn from the trace and whose arrivals follow a Poisson process at 4 requests per second. Lengths are capped at 1024 prompt and 512 output tokens, which keeps the longest sequence inside both the smallest pool and the model's rotary tables. The cache is allocated once at the largest sweep point and reused, with smaller allocators leaving the tail blocks unused. Output goes to `results/scheduling_runs.csv` (one row per run) and `results/scheduling_requests.csv` (one row per request).

Generated tokens per second, mean across seeds with the seed range in brackets:

| KV budget | `fcfs-lcfs` | `fcfs-longest` | `shortest-prompt` | `static-fcfs` |
|---|---|---|---|---|
| 44 MiB (128 blocks) | 376 [344-416] | 358 [333-379] | 392 [355-411] | 317 [286-340] |
| 88 MiB (256 blocks) | 457 [406-487] | 456 [407-481] | 453 [394-484] | 332 [327-339] |
| 176 MiB (512 blocks) | 459 [410-486] | 456 [407-481] | 458 [405-490] | 328 [318-338] |

**Continuous batching beats static by ~40%**, and that result is robust: it holds at every pool size, for every seed, with no overlap between the two groups.

**Victim selection does not move throughput measurably.** At 128 blocks the three continuous policies span 358 to 392 tokens per second, but a single policy spans 344 to 416 across seeds. Seed variance is larger than the gaps between policies, so no ordering among them is supportable from this data. An earlier sweep on a uniform synthetic workload with one seed appeared to show LCFS losing by 9%; that finding did not survive real lengths and repeated seeds, which is the reason both are in place.

**Victim selection does move recompute economics, exactly as the mechanism predicts.** Summed over the three seeds at 128 blocks:

| policy | preemptions | recomputed tokens | tokens per preemption |
|---|---|---|---|
| `fcfs-lcfs` | 42 | 9961 | 237 |
| `fcfs-longest` | 24 | 17079 | 712 |
| `shortest-prompt` | 36 | 9404 | 261 |

Last-come-first-served preempts nearly twice as often as longest-context but redoes a third as much work per preemption, because the newest sequence has the shortest context. Total recomputed work is what differs, not the preemption count — a policy that preempts rarely and expensively is not obviously better than one that preempts often and cheaply. At this scale neither shows up in throughput, which is itself the finding: on a 16 GiB card running a 1.1B model, recompute is cheap enough that victim choice is close to free.

The 18 tests cover: allocator accounting and atomic failure; cache write/gather round-trips through scattered blocks; paged decode against `dense_attention` on a partially filled block; a mixed-length decode batch matching each sequence run alone; incremental decode and chunked prefill both reproducing a single full prefill; and, for the engine, that a tight pool which provably preempts produces byte-identical output to a roomy pool that does not.

## Not implemented
- **Swap to host memory.** Preemption recovery is recompute only.
- **Prefix sharing / copy-on-write.** `BlockAllocator` has no reference counts; adding them
  is the prerequisite.
- **Custom kernels.** Attention is the PyTorch gather path at roughly 10 ms per decode step,
  so absolute throughput is kernel-bound. Policy comparisons hold the kernel constant, but
  no absolute number here should be read as a hardware limit.
