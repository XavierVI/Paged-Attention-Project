"""Runs the KV cache occupancy experiment and records it to DuckDB.

One cell of the experiment is a (model, dataset, allocator, block size, pool capacity,
request rate, maximum batch size, seed) combination. Every cell is scheduled by the policy the paper uses -- first-come-first-serve
admission, last-come first-served preemption -- which is why the policy is not a dimension.
Request lengths are sampled from a preprocessed trace of a real conversation dataset and
arrivals are an open-loop Poisson process, which is how the PagedAttention paper drives its
serving benchmarks.

The target of this experiment is the memory breakdown alone: how the KV cache splits into
token state, reserved space, internal fragmentation and external fragmentation under paged
versus contiguous allocation. That breakdown is only meaningful in a *full* cache. Offered
load is therefore set above what the engine can serve, so the pool stays saturated and the
queue stays backed up for the body of the run; latency under that load is meaningless and
is not the question here. Per-request and per-token rows are still stored, because the
database stores every measurement at the grain it was taken, but nothing in this script
reads them.

Pool capacity is configured in tokens rather than blocks so that sweeping block size holds
the memory budget fixed. Sweeping blocks instead would change capacity and block
granularity together, and the two effects could not be separated.

`--quick` shrinks the grid to one short saturated run for checking the pipeline end to end;
the same code path with more seeds, block sizes and capacities is the full experiment.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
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
from paged_attn.model.config import LLAMA32_1B, TINYLLAMA_1B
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

# Both models are served with TinyLlama's 2048-token context. Llama-3.2's native 131072-token
# window would make the orca-max reservation 16x the whole pool, so no request could ever be
# admitted; capping it, as a server's maximum-context setting does, keeps orca-max comparable
# across models. The longest trace sequence (1024 prompt + 512 output) still fits.
SERVING_CONTEXT_TOKENS = 2048
MODEL_CONFIGS = {
    name: dataclasses.replace(config, max_position_embeddings=SERVING_CONTEXT_TOKENS)
    for name, config in {"tinyllama-1.1b": TINYLLAMA_1B, "llama-3.2-1b": LLAMA32_1B}.items()
}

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

    model: str
    dataset: str
    allocator: str
    pool_tokens: int
    block_size: int
    max_batch_size: int
    num_requests: int
    request_rate_per_second: float
    maximum_output_tokens: int
    seed: int

    @property
    def num_blocks(self) -> int:
        """
        Blocks the pool holds at this cell's granularity. Capacity is configured in tokens,
        so a coarser block means proportionally fewer blocks and the same memory budget.

        @return: Pool size in blocks.
        """
        return self.pool_tokens // self.block_size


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
    @param cell: Run being built; fixes the model vocabulary, request count, arrival rate,
        and seed.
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
            0, MODEL_CONFIGS[cell.model].vocab_size, (prompt_length,), generator=token_generator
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
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """
    Replays one workload under one policy and pool size. The cache is sized for the largest
    pool in the grid and shared across cells; a smaller allocator leaves its tail blocks
    untouched, which avoids reallocating gigabytes of KV cache per run.

    @param model: Model to generate with.
    @param cache: Cache with at least `cell.num_blocks` blocks of `cell.block_size` tokens.
    @param cell: Configuration to run.
    @param length_pairs: Trace pairs the workload samples from.
    @return: Run configuration row, per-step occupancy rows, per-request rows, and
        per-token rows.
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

    configuration = engine.run()
    torch.cuda.synchronize()

    bytes_per_entry = cache.bytes_per_entry
    configuration.update(
        model=cell.model,
        dataset=cell.dataset,
        allocator=cell.allocator,
        seed=cell.seed,
        num_requests=cell.num_requests,
        request_rate_per_second=cell.request_rate_per_second,
        bytes_per_entry=bytes_per_entry,
        capacity_bytes=cell.num_blocks * cell.block_size * bytes_per_entry,
        recorded_at=datetime.datetime.now(),
    )
    return (
        configuration,
        [asdict(sample) for sample in engine.occupancy_samples],
        engine.collect_request_rows(),
        engine.collect_token_rows(),
    )


def parse_arguments() -> argparse.Namespace:
    """
    Builds the command line. `--quick` only changes the defaults of the grid flags, so any
    flag given explicitly still wins.

    @return: Parsed arguments with the grid already resolved.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=pathlib.Path, default=pathlib.Path("results/experiments.duckdb"))
    parser.add_argument("--quick", action="store_true", help="one short run, for checking the pipeline")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_CONFIGS))
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_TRACE_PATHS))
    parser.add_argument(
        "--allocators",
        nargs="+",
        choices=ALLOCATOR_MODES,
        help="paged allocation and/or the Orca reservation baselines to compare it against",
    )
    parser.add_argument(
        "--pool-tokens",
        nargs="+",
        type=int,
        help="KV pool capacities in tokens; each must be a power of two times the block "
        "size, since the buddy allocator halves its pool to reach every order",
    )
    parser.add_argument(
        "--block-sizes", nargs="+", type=int, help="tokens per block, the paged granularity"
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--requests", type=int, help="requests offered per run")
    parser.add_argument("--rates", nargs="+", type=float, help="arrival rates in requests per second")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument(
        "--max-batch-sizes", nargs="+", type=int, help="caps on concurrently running requests"
    )
    arguments = parser.parse_args()

    quick_defaults = {
        "models": ["tinyllama-1.1b"],
        "datasets": ["sharegpt"],
        "allocators": ["paged", "orca-max"],
        "pool_tokens": [8192],
        "block_sizes": [16],
        "seeds": [0],
        "requests": 32,
        "rates": [32.0],
        "max_batch_sizes": [128],
        "max_output_tokens": 128,
    }
    full_defaults = {
        "models": ["tinyllama-1.1b", "llama-3.2-1b"],
        "datasets": ["sharegpt", "alpaca"],
        "allocators": list(ALLOCATOR_MODES),
        "pool_tokens": [16_384],
        "block_sizes": [16],
        "seeds": [0, 1, 2],
        "requests": 256,
        "rates": [8.0, 128.0],
        "max_batch_sizes": [32, 128],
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
    # Model then block size lead the sort so each model is built once and every cell sharing
    # a granularity runs against one cache allocation; rebuilding either per cell would
    # reallocate gigabytes for nothing.
    cells = sorted(
        (
            ExperimentCell(
                model=model_name,
                dataset=dataset,
                allocator=allocator,
                pool_tokens=pool_tokens,
                block_size=block_size,
                max_batch_size=max_batch_size,
                num_requests=arguments.requests,
                request_rate_per_second=rate,
                maximum_output_tokens=arguments.max_output_tokens,
                seed=seed,
            )
            for model_name, dataset, allocator, block_size, pool_tokens, rate, max_batch_size, seed
            in itertools.product(
                arguments.models,
                arguments.datasets,
                arguments.allocators,
                arguments.block_sizes,
                arguments.pool_tokens,
                arguments.rates,
                arguments.max_batch_sizes,
                arguments.seeds,
            )
        ),
        key=lambda cell: (cell.model, cell.block_size),
    )

    device = torch.device("cuda")

    length_pairs_by_dataset = {
        dataset: load_length_pairs(DATASET_TRACE_PATHS[dataset], arguments.max_output_tokens)
        for dataset in arguments.datasets
    }
    database = ExperimentDatabase(arguments.database)
    print(f"{len(cells)} cells -> {arguments.database}")

    model = None
    cache = None
    loaded_model_name = None
    cached_block_size = None
    try:
        print("="*80)
        for i, cell in enumerate(cells):
            print("-"*80)
            print(f"Running {i+1} / {len(cells)}")
            if cell.model != loaded_model_name:
                # Drop the previous model and its cache before building the next, so two
                # models never hold GPU memory at once.
                model = cache = None
                torch.cuda.empty_cache()
                torch.manual_seed(0)
                with device:
                    model = PagedTransformer(MODEL_CONFIGS[cell.model]).to(DTYPE).eval()
                loaded_model_name = cell.model
                cached_block_size = None
            if cell.block_size != cached_block_size:
                cache = model.new_cache(
                    max(arguments.pool_tokens) // cell.block_size,
                    cell.block_size,
                    DTYPE,
                    device,
                )
                cached_block_size = cell.block_size
            configuration, occupancy_rows, request_rows, token_rows = run_cell(
                model, cache, cell, length_pairs_by_dataset[cell.dataset]
            )
            run_id = database.record_run(
                configuration, occupancy_rows, request_rows, token_rows
            )
            print(
                f"{run_id}  {cell.model:14s} {cell.dataset:8s} {cell.allocator:11s} "
                f"{cell.pool_tokens:6d} tok / {cell.block_size:3d} per block  "
                f"rate {cell.request_rate_per_second:5.1f}  batch {cell.max_batch_size:3d}  "
                f"seed {cell.seed}  "
                f"{configuration['steps']:6d} steps  "
                f"{configuration['wall_seconds']:7.1f} s  "
                f"stored {len(occupancy_rows):6d} step rows  "
                f"{len(request_rows):4d} request rows  "
                f"{len(token_rows):7d} token rows"
            )
    finally:
        database.close()
    print(f"wrote {arguments.database}")
    print("="*80)


if __name__ == "__main__":
    main()
