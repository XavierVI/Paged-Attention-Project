"""Runs the KV cache occupancy experiment and records it to DuckDB.

One cell of the experiment is a (dataset, allocator, pool size, seed) combination. Every
cell is scheduled by the policy the paper uses -- first-come-first-serve admission,
last-come first-served preemption -- which is why the policy is not a dimension. Request
lengths are sampled from a preprocessed trace of a real conversation dataset and arrivals
are an open-loop Poisson process at a fixed rate, which is how the PagedAttention paper
drives its serving benchmarks. Every cell writes one summary row, one row per scheduler
step holding that step's cache state vector, and one row per finished request.

`--quick` shrinks the grid to a single short run for checking the pipeline end to end; the
same code path with more seeds and pool sizes is the full experiment.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import pathlib
import random
from dataclasses import asdict, dataclass

import torch

from paged_attn.bench.experiment_database import ExperimentDatabase
from paged_attn.engine.engine import InferenceEngine
from paged_attn.engine.policies import CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED
from paged_attn.engine.request import Request
from paged_attn.kv_cache.block_allocator import BlockAllocator
from paged_attn.kv_cache.contiguous_allocator import RESERVATION_RULES, BuddyBlockAllocator
from paged_attn.model.config import TINYLLAMA_1B
from paged_attn.model.transformer import PagedTransformer

# The trace tail runs to hundreds of thousands of tokens. The floor drops degenerate turns
# and the prompt ceiling keeps one sequence inside both the smallest pool and the model's
# rotary tables; the output ceiling is a command-line knob because it sets run length.
MINIMUM_TRACE_TOKENS = 8
MAXIMUM_PROMPT_TOKENS = 1024
DATASET_TRACE_PATHS = {
    "sharegpt": pathlib.Path("data/sharegpt_lengths.csv"),
    "alpaca": pathlib.Path("data/alpaca_lengths.csv"),
}
DTYPE = torch.float16

# The paper's three Orca baselines differ only in how much space they reserve for the
# output, and all three are assumed to use buddy allocation (PagedAttention section 6.1).
# "request-maximum" is deliberately absent: with the output length taken from the trace it
# returns exactly what "oracle" returns, so running both would produce a duplicate column.
RESERVING_BASELINES = {
    "orca-oracle": "oracle",
    "orca-pow2": "next-power-of-two",
    "orca-max": "model-maximum",
}
ALLOCATOR_MODES = ("paged", *RESERVING_BASELINES)


@dataclass(frozen=True)
class ExperimentCell:
    """One run of the experiment: the workload, the memory budget, and the seed to draw with."""

    dataset: str
    allocator: str
    num_blocks: int
    block_size: int
    max_batch_size: int
    num_requests: int
    request_rate_per_second: float
    maximum_output_tokens: int
    seed: int


def load_length_pairs(path: pathlib.Path, maximum_output_tokens: int) -> list[tuple[int, int]]:
    """
    Reads a preprocessed trace and keeps the length pairs this model and run can execute.

    @param path: CSV of prompt_length,output_length token counts.
    @param maximum_output_tokens: Longest generation to keep, which bounds run length.
    @return: Usable (prompt_length, output_length) pairs in trace order.
    """
    with path.open() as handle:
        pairs = [
            (int(row["prompt_length"]), int(row["output_length"]))
            for row in csv.DictReader(handle)
        ]
    return [
        (prompt_length, output_length)
        for prompt_length, output_length in pairs
        if MINIMUM_TRACE_TOKENS <= prompt_length <= MAXIMUM_PROMPT_TOKENS
        and MINIMUM_TRACE_TOKENS <= output_length <= maximum_output_tokens
    ]


def build_workload(
    length_pairs: list[tuple[int, int]],
    cell: ExperimentCell,
) -> list[Request]:
    """
    Draws one workload: lengths sampled uniformly from the trace, inter-arrival times drawn
    exponentially so arrivals form a Poisson process at the cell's rate. Prompt contents are
    random token identifiers, since the model carries random weights and only the lengths
    affect memory or time.

    @param length_pairs: Trace pairs to sample from.
    @param cell: Run being built; fixes the request count, arrival rate, and seed.
    @return: Requests in arrival order, arrival times in seconds from run start.
    """
    sampler = random.Random(cell.seed)
    token_generator = torch.Generator().manual_seed(cell.seed)
    requests = []
    arrival_time = 0.0
    for request_id in range(cell.num_requests):
        prompt_length, output_length = sampler.choice(length_pairs)
        arrival_time += sampler.expovariate(cell.request_rate_per_second)
        prompt_token_ids = torch.randint(
            0, TINYLLAMA_1B.vocab_size, (prompt_length,), generator=token_generator
        ).tolist()
        requests.append(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt_token_ids,
                max_new_tokens=output_length,
                arrival_time=arrival_time,
            )
        )
    return requests


def run_cell(
    model: PagedTransformer,
    cache,
    cell: ExperimentCell,
    length_pairs: list[tuple[int, int]],
) -> tuple[dict, list[dict], list[dict]]:
    """
    Replays one workload under one policy and pool size. The cache is sized for the largest
    pool in the grid and shared across cells; a smaller allocator leaves its tail blocks
    untouched, which avoids reallocating gigabytes of KV cache per run.

    @param model: Model to generate with.
    @param cache: Cache with at least `cell.num_blocks` blocks of `cell.block_size` tokens.
    @param cell: Configuration to run.
    @param length_pairs: Trace pairs the workload samples from.
    @return: Run summary row, per-step occupancy rows, and per-request rows.
    """
    if cell.allocator == "paged":
        allocator = BlockAllocator(num_blocks=cell.num_blocks, block_size=cell.block_size)
        reservation_rule = None
    else:
        allocator = BuddyBlockAllocator(num_blocks=cell.num_blocks, block_size=cell.block_size)
        reservation_rule = RESERVATION_RULES[RESERVING_BASELINES[cell.allocator]]
    engine = InferenceEngine(
        model,
        cache,
        allocator,
        CONTINUOUS_FCFS_LAST_COME_FIRST_SERVED,
        cell.max_batch_size,
        reservation_rule=reservation_rule,
    )
    for request in build_workload(length_pairs, cell):
        engine.add_request(request)

    summary = engine.run()
    torch.cuda.synchronize()

    bytes_per_entry = cache.bytes_per_entry
    summary.update(
        dataset=cell.dataset,
        allocator=cell.allocator,
        seed=cell.seed,
        num_requests=cell.num_requests,
        request_rate_per_second=cell.request_rate_per_second,
        bytes_per_entry=bytes_per_entry,
        capacity_bytes=cell.num_blocks * cell.block_size * bytes_per_entry,
        recorded_at=datetime.datetime.now(),
    )
    return summary, [asdict(sample) for sample in engine.occupancy_samples], engine.collect_request_metrics()


def parse_arguments() -> argparse.Namespace:
    """
    Builds the command line. `--quick` only changes the defaults of the grid flags, so any
    flag given explicitly still wins.

    @return: Parsed arguments with the grid already resolved.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=pathlib.Path, default=pathlib.Path("results/experiments.duckdb"))
    parser.add_argument("--quick", action="store_true", help="one short run, for checking the pipeline")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_TRACE_PATHS))
    parser.add_argument(
        "--allocators",
        nargs="+",
        choices=ALLOCATOR_MODES,
        help="paged allocation and/or the Orca reservation baselines to compare it against",
    )
    parser.add_argument("--pool-sizes", nargs="+", type=int, help="KV pool sizes in blocks")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--requests", type=int, help="requests offered per run")
    parser.add_argument("--rate", type=float, help="arrival rate in requests per second")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=8)
    arguments = parser.parse_args()

    quick_defaults = {
        "datasets": ["sharegpt"],
        "allocators": ["paged", "orca-max"],
        "pool_sizes": [128],
        "seeds": [0],
        "requests": 4,
        "rate": 4.0,
        "max_output_tokens": 64,
    }
    full_defaults = {
        "datasets": sorted(DATASET_TRACE_PATHS),
        "allocators": list(ALLOCATOR_MODES),
        "pool_sizes": [128, 256, 512],
        "seeds": [0, 1, 2],
        "requests": 16,
        "rate": 4.0,
        "max_output_tokens": 512,
    }
    defaults = quick_defaults if arguments.quick else full_defaults
    for name, value in defaults.items():
        if getattr(arguments, name) is None:
            setattr(arguments, name, value)
    return arguments


def main() -> None:
    """Runs every cell of the grid and records each one to the database as it completes."""
    arguments = parse_arguments()
    cells = [
        ExperimentCell(
            dataset=dataset,
            allocator=allocator,
            num_blocks=num_blocks,
            block_size=arguments.block_size,
            max_batch_size=arguments.max_batch_size,
            num_requests=arguments.requests,
            request_rate_per_second=arguments.rate,
            maximum_output_tokens=arguments.max_output_tokens,
            seed=seed,
        )
        for dataset, allocator, num_blocks, seed in itertools.product(
            arguments.datasets, arguments.allocators, arguments.pool_sizes, arguments.seeds
        )
    ]

    device = torch.device("cuda")
    torch.manual_seed(0)
    with device:
        model = PagedTransformer(TINYLLAMA_1B).to(DTYPE).eval()
    cache = model.new_cache(max(arguments.pool_sizes), arguments.block_size, DTYPE, device)

    length_pairs_by_dataset = {
        dataset: load_length_pairs(DATASET_TRACE_PATHS[dataset], arguments.max_output_tokens)
        for dataset in arguments.datasets
    }
    database = ExperimentDatabase(arguments.database)
    print(f"{len(cells)} cells -> {arguments.database}")

    try:
        for cell in cells:
            summary, occupancy_rows, request_rows = run_cell(
                model, cache, cell, length_pairs_by_dataset[cell.dataset]
            )
            run_id = database.record_run(summary, occupancy_rows, request_rows)
            # Internal fragmentation is now a level held across a request's life rather
            # than a one-step spike, so the mean over steps is the comparable figure.
            mean_internal_fragmentation_mib = (
                sum(row["internal_fragmentation_bytes"] for row in occupancy_rows)
                / max(len(occupancy_rows), 1)
                / 1024**2
            )
            mean_token_state_mib = (
                sum(row["token_state_bytes"] for row in occupancy_rows)
                / max(len(occupancy_rows), 1)
                / 1024**2
            )
            peak_reserved_mib = max(
                (row["reserved_bytes"] for row in occupancy_rows), default=0
            ) / 1024**2
            print(
                f"{run_id}  {cell.dataset:8s} {cell.allocator:11s} "
                f"{cell.num_blocks:4d} blocks  seed {cell.seed}  "
                f"{summary['steps']:5d} steps  "
                f"{summary['tokens_per_second']:7.1f} tok/s  "
                f"preempt {summary['preemptions']:3d}  "
                f"token state {mean_token_state_mib:6.2f} MiB  "
                f"mean internal frag {mean_internal_fragmentation_mib:7.2f} MiB  "
                f"peak reserved {peak_reserved_mib:6.2f} MiB"
            )
    finally:
        database.close()
    print(f"wrote {arguments.database}")


if __name__ == "__main__":
    main()
