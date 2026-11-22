"""Sweeps KV pool size against scheduling policy under an open-loop Poisson arrival process.

Request lengths are sampled from a real conversation trace, preprocessed into token-count
pairs by `scripts/preprocess_trace.py`; arrivals are exponential inter-arrival times at a
fixed rate in seconds. The same workload is replayed for every configuration and repeated
over several seeds, so differences come from the policy and the memory budget rather than
from one lucky draw. Writes one row per run and one row per request to `results/`.

This is a policy sweep whose output is a table meant to be read directly, so it rolls each
run up to one printed line here. The occupancy experiment does not: `scripts/run_experiment.py`
stores every measurement at its own grain and leaves summarizing to the query.
"""
from __future__ import annotations

import csv
import pathlib
import random

import torch

from paged_attn.engine.engine import InferenceEngine
from paged_attn.engine.policies import ALL_POLICIES, SchedulingPolicy
from paged_attn.engine.request import Request
from paged_attn.kv_cache.block_allocator import BlockAllocator
from paged_attn.model.config import TINYLLAMA_1B
from paged_attn.model.transformer import PagedTransformer

BLOCK_SIZE = 16
POOL_SIZES_IN_BLOCKS = [128, 256, 512]
MAX_BATCH_SIZE = 8
NUM_REQUESTS = 16
REQUEST_RATE_PER_SECOND = 4.0
SEEDS = (0, 1, 2)
# The trace tail runs to hundreds of thousands of tokens; cap both sides so a single
# sequence fits the smallest pool and the model's rotary tables, and so the sweep finishes.
MIN_TOKENS = 8
MAX_PROMPT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 512
TRACE_PATH = pathlib.Path("data/sharegpt_lengths.csv")
DTYPE = torch.float16
RESULTS_DIRECTORY = pathlib.Path("results")


def load_length_pairs(path: pathlib.Path) -> list[tuple[int, int]]:
    """
    Reads the preprocessed trace and keeps the pairs this model and sweep can actually run.

    @param path: CSV of prompt_length,output_length token counts.
    @return: Usable (prompt_length, output_length) pairs.
    """
    with path.open() as handle:
        pairs = [
            (int(row["prompt_length"]), int(row["output_length"]))
            for row in csv.DictReader(handle)
        ]
    return [
        (prompt_length, output_length)
        for prompt_length, output_length in pairs
        if MIN_TOKENS <= prompt_length <= MAX_PROMPT_TOKENS
        and MIN_TOKENS <= output_length <= MAX_OUTPUT_TOKENS
    ]


def build_workload(length_pairs: list[tuple[int, int]], seed: int) -> list[Request]:
    """
    Draws one workload: lengths sampled from the trace, arrivals from a Poisson process at
    `REQUEST_RATE_PER_SECOND`. Prompt contents are random token identifiers, since the model
    carries random weights and only the lengths affect memory or time.

    @param length_pairs: Trace pairs to sample from.
    @param seed: Seed fixing both the sampled lengths and the arrival times.
    @return: Requests ordered by arrival, with arrival times in seconds from run start.
    """
    sampler = random.Random(seed)
    token_generator = torch.Generator().manual_seed(seed)
    requests = []
    arrival_time = 0.0
    for request_id in range(NUM_REQUESTS):
        prompt_length, output_length = sampler.choice(length_pairs)
        arrival_time += sampler.expovariate(REQUEST_RATE_PER_SECOND)
        prompt = torch.randint(
            0, TINYLLAMA_1B.vocab_size, (prompt_length,), generator=token_generator
        ).tolist()
        requests.append(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt,
                max_new_tokens=output_length,
                arrival_time=arrival_time,
            )
        )
    return requests


def run_configuration(
    model: PagedTransformer,
    cache,
    policy: SchedulingPolicy,
    num_blocks: int,
    workload: list[Request],
) -> tuple[dict, list[dict]]:
    """
    Replays the workload once under one policy and pool size. The cache is sized for the
    largest sweep point and shared across configurations; a smaller allocator simply leaves
    its tail blocks unused, which keeps the sweep from reallocating gigabytes per run.

    @param model: Model to generate with.
    @param cache: Cache sized for at least `num_blocks` blocks.
    @param policy: Scheduling policy under test.
    @param num_blocks: Blocks the allocator may hand out, the KV memory budget.
    @param workload: Requests to replay, freshly built so no state carries between runs.
    @return: Run summary row and the per-request rows. The engine reports raw rows, so the
        run-level throughput and totals in the summary are rolled up here.
    """
    allocator = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    engine = InferenceEngine(model, cache, allocator, policy, MAX_BATCH_SIZE)
    for request in workload:
        engine.add_request(request)

    summary = engine.run()
    torch.cuda.synchronize()

    request_rows = engine.collect_request_rows()
    wall_seconds = summary["wall_seconds"]
    generated_tokens = len(engine.collect_token_rows())
    summary.update(
        requests=len(request_rows),
        generated_tokens=generated_tokens,
        tokens_per_second=generated_tokens / wall_seconds if wall_seconds else 0.0,
        preemptions=sum(row["preemptions"] for row in request_rows),
        recomputed_tokens=sum(row["recomputed_tokens"] for row in request_rows),
        mean_running_batch=(
            sum(sample.running_request_count for sample in engine.occupancy_samples)
            / len(engine.occupancy_samples)
            if engine.occupancy_samples
            else 0.0
        ),
        mean_token_state_share=(
            sum(
                sample.token_state_bytes / sample.capacity_bytes
                for sample in engine.occupancy_samples
            )
            / len(engine.occupancy_samples)
            if engine.occupancy_samples
            else 0.0
        ),
    )
    return summary, request_rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    """
    Writes rows as CSV, taking the header from the first row.

    @param path: Destination file, overwritten if present.
    @param rows: Non-empty list of rows sharing the same keys.
    """
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Runs the full sweep, writes both CSVs, and prints the run table."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    with device:
        model = PagedTransformer(TINYLLAMA_1B).to(DTYPE).eval()
    cache = model.new_cache(max(POOL_SIZES_IN_BLOCKS), BLOCK_SIZE, DTYPE, device)
    bytes_per_block = BLOCK_SIZE * TINYLLAMA_1B.kv_bytes_per_token(DTYPE.itemsize)

    length_pairs = load_length_pairs(TRACE_PATH)
    print(
        f"trace: {TRACE_PATH}, {len(length_pairs)} usable pairs, "
        f"{NUM_REQUESTS} requests at {REQUEST_RATE_PER_SECOND} req/s, seeds {SEEDS}"
    )

    summary_rows, request_rows = [], []
    for num_blocks in POOL_SIZES_IN_BLOCKS:
        for policy in ALL_POLICIES:
            for seed in SEEDS:
                summary, requests = run_configuration(
                    model, cache, policy, num_blocks, build_workload(length_pairs, seed)
                )
                summary["kv_budget_mib"] = num_blocks * bytes_per_block / 1024**2
                summary["seed"] = seed
                summary["request_rate_per_second"] = REQUEST_RATE_PER_SECOND
                summary_rows.append(summary)
                for row in requests:
                    row["seed"] = seed
                request_rows.extend(requests)
                print(
                    f"{policy.name:32s} {num_blocks:5d} blocks "
                    f"({summary['kv_budget_mib']:6.0f} MiB) seed {seed}  "
                    f"{summary['tokens_per_second']:7.1f} tok/s  "
                    f"preempt {summary['preemptions']:3d}  "
                    f"recompute {summary['recomputed_tokens']:6d}  "
                    f"batch {summary['mean_running_batch']:4.1f}  "
                    f"token state {summary['mean_token_state_share']:5.1%}"
                )

    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    write_csv(RESULTS_DIRECTORY / "scheduling_runs.csv", summary_rows)
    write_csv(RESULTS_DIRECTORY / "scheduling_requests.csv", request_rows)
    print(f"\nwrote {RESULTS_DIRECTORY / 'scheduling_runs.csv'} and "
          f"{RESULTS_DIRECTORY / 'scheduling_requests.csv'}")


if __name__ == "__main__":
    main()
