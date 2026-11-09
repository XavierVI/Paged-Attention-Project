"""Iteration-level scheduler: one decode step per iteration, admitting and preempting
around a fixed block pool.

Each step admits what the policy's queue order allows and the pool can hold, then decodes
exactly one token for every running request. When the pool cannot cover the blocks that
step needs, the policy names a victim, whose blocks are freed and whose tokens are
recomputed when it is admitted again.

Arrivals are open loop: a request becomes admissible when wall-clock time reaches its
`arrival_time`, and an idle engine sleeps until the next one instead of spinning. Offered
load is therefore held fixed in seconds across configurations that run at different
speeds, which is what makes latency comparable between them.
"""
from __future__ import annotations

import time

import torch

from paged_attn.engine.policies import SchedulingPolicy
from paged_attn.engine.request import Request, RequestState
from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable, OutOfBlocksError
from paged_attn.kv_cache.paged_cache import PagedKVCache, build_slot_table
from paged_attn.model.transformer import DecodeInput, PagedTransformer, PrefillInput


def percentile(sorted_values: list[float], fraction: float) -> float:
    """
    Reads a percentile off an already sorted list by nearest rank, which avoids pulling in
    an interpolation convention that would be noise at these sample counts.

    @param sorted_values: Values sorted ascending; must be non-empty.
    @param fraction: Percentile position in [0, 1], for example 0.99.
    @return: The value at that rank.
    """
    index = min(len(sorted_values) - 1, int(fraction * (len(sorted_values) - 1) + 0.5))
    return sorted_values[index]


class InferenceEngine:
    """
    Continuous-batching engine over one paged KV cache, parameterized by a scheduling
    policy. Sampling is greedy, since this measures scheduling rather than output quality.
    """

    def __init__(
        self,
        model: PagedTransformer,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        policy: SchedulingPolicy,
        max_batch_size: int,
    ) -> None:
        """
        Wires a model and a block pool to a policy. The cache and allocator must describe
        the same pool, which is what bounds how many sequences can run at once.

        @param model: Model to run prefill and decode with.
        @param cache: Paged cache holding every request's keys and values.
        @param allocator: Allocator renting out that cache's blocks.
        @param policy: Queue order and preemption rule to schedule by.
        @param max_batch_size: Most requests allowed to run concurrently, which also fixes
            the batch size of the static-batching baseline.
        """
        self.model = model
        self.cache = cache
        self.allocator = allocator
        self.policy = policy
        self.max_batch_size = max_batch_size
        self.device = cache.device

        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.step_index = 0
        self.preemption_count = 0
        self.kv_utilization_samples: list[float] = []
        self.running_batch_sizes: list[int] = []
        self.run_start_time = 0.0

    def add_request(self, request: Request) -> None:
        """
        Queues a request, which becomes admissible on the step matching its arrival.

        @param request: Request to enqueue; its prompt must fit the pool on its own.
        """
        blocks_for_prompt = -(-request.prompt_length // self.allocator.block_size)
        if blocks_for_prompt > self.allocator.num_blocks:
            raise ValueError(
                f"request {request.request_id} needs {blocks_for_prompt} blocks, "
                f"pool holds {self.allocator.num_blocks}"
            )
        self.waiting.append(request)

    def run(self, max_steps: int = 100_000) -> dict:
        """
        Steps until every request has finished, sleeping through gaps where the engine has
        nothing to run and the next arrival is still in the future.

        @param max_steps: Safety bound on iterations; exceeding it raises rather than hangs.
        @return: Run summary as produced by `summarize_run`.
        """
        self.run_start_time = time.perf_counter()
        while self.waiting or self.running:
            if self.step_index >= max_steps:
                raise RuntimeError(f"exceeded {max_steps} steps with work outstanding")
            self.wait_for_next_arrival()
            self.step()
        return self.summarize_run()

    def elapsed_seconds(self) -> float:
        """
        Time since the run began, the clock every arrival and latency is measured against.

        @return: Seconds since `run` started.
        """
        return time.perf_counter() - self.run_start_time

    def wait_for_next_arrival(self) -> None:
        """
        Sleeps out an idle gap. With nothing running and every queued request still in the
        future, stepping would burn CPU without advancing anything; an engine that has
        drained its queue early should simply wait for the load generator.
        """
        if self.running or not self.waiting:
            return
        delay = min(request.arrival_time for request in self.waiting) - self.elapsed_seconds()
        if delay > 0:
            time.sleep(delay)

    def step(self) -> None:
        """Runs one scheduler iteration: admit, then decode one token per running request."""
        if self.policy.admits_continuously or not self.running:
            self.admit_waiting_requests()
        self.decode_running_requests()
        self.kv_utilization_samples.append(self.allocator.utilization)
        self.running_batch_sizes.append(len(self.running))
        self.step_index += 1

    def admit_waiting_requests(self) -> None:
        """
        Drains the queue in the policy's order while the batch has room and the pool can
        cover another prefill, stopping at the first request that does not fit so a large
        prompt cannot be starved by repeatedly admitting smaller ones behind it.
        """
        now = self.elapsed_seconds()
        arrived_requests = [request for request in self.waiting if request.arrival_time <= now]
        for request in self.policy.order_waiting_requests(arrived_requests):
            if len(self.running) >= self.max_batch_size:
                return
            try:
                self.prefill_request(request)
            except OutOfBlocksError:
                return

    def prefill_request(self, request: Request) -> None:
        """
        Admits one request by caching its whole context in a single prefill, which on a
        re-admission after preemption is the recompute cost the policy comparison is about.
        Raises OutOfBlocksError without touching the request if the pool cannot hold it.

        @param request: Waiting request to admit.
        """
        token_ids = request.cached_token_ids()
        block_table = BlockTable(self.allocator)
        slot_indices = block_table.append_tokens(len(token_ids))

        is_recompute = bool(request.generated_token_ids)
        with torch.inference_mode():
            hidden = self.model(
                torch.tensor(token_ids, device=self.device),
                torch.arange(len(token_ids), device=self.device),
                self.cache,
                PrefillInput(
                    slot_indices=torch.tensor(slot_indices, device=self.device), past_length=0
                ),
            )
            if not is_recompute:
                first_token_id = int(self.model.compute_logits(hidden[-1:]).argmax(-1))
                request.generated_token_ids.append(first_token_id)
                request.token_times.append(self.elapsed_seconds())

        if is_recompute:
            request.recomputed_token_count += len(token_ids)
        request.block_table = block_table
        request.state = RequestState.RUNNING
        request.admission_time = self.elapsed_seconds()
        request.admission_step = self.step_index
        self.waiting.remove(request)
        self.running.append(request)

    def decode_running_requests(self) -> None:
        """
        Advances every running request by one token in a single batched forward, after
        freeing enough blocks for the step to be satisfiable, then retires whatever finished.
        """
        if not self.running:
            return
        self.preempt_until_step_fits()
        if not self.running:
            return

        write_slots = torch.tensor(
            [request.block_table.append_tokens(1)[0] for request in self.running],
            device=self.device,
        )
        positions = torch.tensor(
            [request.block_table.num_tokens - 1 for request in self.running], device=self.device
        )
        slot_table, valid_mask = build_slot_table(
            [request.block_table for request in self.running], self.device
        )
        with torch.inference_mode():
            hidden = self.model(
                torch.tensor([request.pending_token_id for request in self.running], device=self.device),
                positions,
                self.cache,
                DecodeInput(write_slots=write_slots, slot_table=slot_table, valid_mask=valid_mask),
            )
            next_token_ids = self.model.compute_logits(hidden).argmax(-1).tolist()

        now = self.elapsed_seconds()
        for request, token_id in zip(self.running, next_token_ids):
            request.generated_token_ids.append(token_id)
            request.token_times.append(now)

        for request in [request for request in self.running if request.is_finished]:
            self.retire_request(request)

    def preempt_until_step_fits(self) -> None:
        """
        Frees blocks until this step's growth is satisfiable. Only sequences whose context is
        exactly block-aligned need a new block, so the demand is usually far below the batch
        size; victims are chosen by the policy and go back to the queue to be recomputed.
        """
        while True:
            blocks_needed = sum(
                1
                for request in self.running
                if request.block_table.num_tokens % self.allocator.block_size == 0
            )
            if blocks_needed <= self.allocator.num_free_blocks:
                return
            if len(self.running) <= 1:
                raise RuntimeError(
                    "pool cannot grow a single sequence further; raise the block count "
                    "or lower max_new_tokens"
                )
            self.preempt_request(self.policy.select_preemption_victim(self.running))

    def preempt_request(self, request: Request) -> None:
        """
        Takes a running request's blocks away and returns it to the queue, keeping its
        generated tokens so re-admission recomputes them rather than losing them.

        @param request: Victim chosen by the policy.
        """
        request.block_table.free()
        request.block_table = None
        request.state = RequestState.WAITING
        request.preemption_count += 1
        self.preemption_count += 1
        self.running.remove(request)
        self.waiting.append(request)

    def retire_request(self, request: Request) -> None:
        """
        Releases a finished request's blocks, which is what lets the next admission happen.

        @param request: Request that has generated its full token budget.
        """
        request.block_table.free()
        request.block_table = None
        request.state = RequestState.FINISHED
        request.finish_time = self.elapsed_seconds()
        self.running.remove(request)
        self.finished.append(request)

    def collect_request_metrics(self) -> list[dict]:
        """
        Builds the per-request rows the benchmark writes to CSV, one per finished request.

        @return: Row per request with queue delay, time to first token, inter-token latency
            statistics and end-to-end time in milliseconds, plus preemption and recomputed
            token counts.
        """
        rows = []
        for request in sorted(self.finished, key=lambda finished: finished.request_id):
            token_times = request.token_times
            inter_token_gaps_ms = sorted(
                (later - earlier) * 1e3
                for earlier, later in zip(token_times, token_times[1:])
            )
            rows.append(
                {
                    "policy": self.policy.name,
                    "num_blocks": self.allocator.num_blocks,
                    "request_id": request.request_id,
                    "prompt_length": request.prompt_length,
                    "generated_tokens": len(request.generated_token_ids),
                    "arrival_time_s": request.arrival_time,
                    "queue_delay_ms": (request.admission_time - request.arrival_time) * 1e3,
                    "time_to_first_token_ms": (token_times[0] - request.arrival_time) * 1e3,
                    "mean_inter_token_ms": (
                        sum(inter_token_gaps_ms) / len(inter_token_gaps_ms)
                        if inter_token_gaps_ms
                        else 0.0
                    ),
                    "p99_inter_token_ms": (
                        percentile(inter_token_gaps_ms, 0.99) if inter_token_gaps_ms else 0.0
                    ),
                    "end_to_end_ms": (request.finish_time - request.arrival_time) * 1e3,
                    "preemptions": request.preemption_count,
                    "recomputed_tokens": request.recomputed_token_count,
                }
            )
        return rows

    def summarize_run(self) -> dict:
        """
        Aggregates the whole run into the single row per configuration that the sweep plots.

        @return: Row with step count, wall time, generated-token throughput, preemption and
            recompute totals, and mean and peak KV pool utilization.
        """
        generated_tokens = sum(len(request.generated_token_ids) for request in self.finished)
        wall_seconds = self.elapsed_seconds()
        return {
            "policy": self.policy.name,
            "num_blocks": self.allocator.num_blocks,
            "block_size": self.allocator.block_size,
            "max_batch_size": self.max_batch_size,
            "requests": len(self.finished),
            "steps": self.step_index,
            "wall_seconds": wall_seconds,
            "generated_tokens": generated_tokens,
            "tokens_per_second": generated_tokens / wall_seconds if wall_seconds else 0.0,
            "requests_per_second": len(self.finished) / wall_seconds if wall_seconds else 0.0,
            "preemptions": self.preemption_count,
            "recomputed_tokens": sum(
                request.recomputed_token_count for request in self.finished
            ),
            "mean_kv_utilization": (
                sum(self.kv_utilization_samples) / len(self.kv_utilization_samples)
                if self.kv_utilization_samples
                else 0.0
            ),
            "peak_kv_utilization": max(self.kv_utilization_samples, default=0.0),
            "mean_running_batch": (
                sum(self.running_batch_sizes) / len(self.running_batch_sizes)
                if self.running_batch_sizes
                else 0.0
            ),
        }
