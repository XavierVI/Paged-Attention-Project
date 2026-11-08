"""Sweeps KV pool size against scheduling policy on one fixed synthetic workload.

The same requests, prompts, and arrival steps are replayed for every configuration, so
differences in throughput and latency come only from the policy and the memory budget.
Writes one row per run and one row per request to `results/`, and prints the run table.
"""
from __future__ import annotations

import csv
import pathlib

import torch

from paged_attn.engine.engine import InferenceEngine
from paged_attn.engine.policies import ALL_POLICIES, SchedulingPolicy
from paged_attn.engine.request import Request
from paged_attn.kv_cache.block_allocator import BlockAllocator
from paged_attn.model.config import TINYLLAMA_1B
from paged_attn.model.transformer import PagedTransformer

BLOCK_SIZE = 16
POOL_SIZES_IN_BLOCKS = [48, 96, 192, 384]
MAX_BATCH_SIZE = 8
NUM_REQUESTS = 12
PROMPT_LENGTH_RANGE = (128, 512)
MAX_NEW_TOKENS = 48
ARRIVAL_STEP_SPACING = 3
DTYPE = torch.float16
RESULTS_DIRECTORY = pathlib.Path("results")


def build_workload() -> list[Request]:
    """
    Draws the fixed request set every configuration replays, staggering arrivals so the
    queue, and therefore the admission policy, actually matters.

    @return: Fresh requests with seeded prompts, in request-identifier order.
    """
    generator = torch.Generator().manual_seed(0)
    requests = []
    for request_id in range(NUM_REQUESTS):
        prompt_length = int(
            torch.randint(*PROMPT_LENGTH_RANGE, (1,), generator=generator).item()
        )
        prompt = torch.randint(
            0, TINYLLAMA_1B.vocab_size, (prompt_length,), generator=generator
        ).tolist()
        requests.append(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                arrival_step=request_id * ARRIVAL_STEP_SPACING,
            )
        )
    return requests


def run_configuration(
    model: PagedTransformer,
    cache,
    policy: SchedulingPolicy,
    num_blocks: int,
) -> tuple[dict, list[dict]]:
    """
    Replays the workload once under one policy and pool size. The cache is sized for the
    largest sweep point and shared across configurations; a smaller allocator simply leaves
    its tail blocks unused, which keeps the sweep from reallocating gigabytes per run.

    @param model: Model to generate with.
    @param cache: Cache sized for at least `num_blocks` blocks.
    @param policy: Scheduling policy under test.
    @param num_blocks: Blocks the allocator may hand out, the KV memory budget.
    @return: Run summary row and the per-request rows.
    """
    allocator = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    engine = InferenceEngine(model, cache, allocator, policy, MAX_BATCH_SIZE)
    for request in build_workload():
        engine.add_request(request)

    summary = engine.run()
    torch.cuda.synchronize()
    return summary, engine.collect_request_metrics()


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

    summary_rows, request_rows = [], []
    for num_blocks in POOL_SIZES_IN_BLOCKS:
        for policy in ALL_POLICIES:
            summary, requests = run_configuration(model, cache, policy, num_blocks)
            summary["kv_budget_mib"] = num_blocks * bytes_per_block / 1024**2
            summary_rows.append(summary)
            request_rows.extend(requests)
            print(
                f"{policy.name:24s} {num_blocks:4d} blocks "
                f"({summary['kv_budget_mib']:6.0f} MiB)  "
                f"{summary['steps']:4d} steps  "
                f"{summary['tokens_per_second']:7.1f} tok/s  "
                f"preempt {summary['preemptions']:3d}  "
                f"recompute {summary['recomputed_tokens']:6d}  "
                f"batch {summary['mean_running_batch']:4.1f}  "
                f"kv {summary['mean_kv_utilization']:5.1%}"
            )

    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    write_csv(RESULTS_DIRECTORY / "scheduling_runs.csv", summary_rows)
    write_csv(RESULTS_DIRECTORY / "scheduling_requests.csv", request_rows)
    print(f"\nwrote {RESULTS_DIRECTORY / 'scheduling_runs.csv'} and "
          f"{RESULTS_DIRECTORY / 'scheduling_requests.csv'}")


if __name__ == "__main__":
    main()
