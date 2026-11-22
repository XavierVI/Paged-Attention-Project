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

from paged_attn.bench.cache_occupancy import CacheOccupancy, measure_cache_occupancy
from paged_attn.engine.policies import SchedulingPolicy
from paged_attn.engine.request import Request, RequestState
from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable, OutOfBlocksError
from paged_attn.kv_cache.contiguous_allocator import ContiguousBlockTable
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
    Continuous-batching engine over one KV cache, parameterized by a scheduling policy and
    by how memory is handed out. Sampling is greedy, since this measures scheduling rather
    than output quality.

    Without a reservation rule the engine allocates one block at a time from a paged pool.
    With one it reserves a contiguous extent covering the whole sequence at admission,
    which is the Orca baseline the paper compares against; the rule decides how much that
    extent over-provisions.
    """

    def __init__(
        self,
        model: PagedTransformer,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        policy: SchedulingPolicy,
        max_batch_size: int,
        reservation_rule=None,
    ) -> None:
        """
        Wires a model and a block pool to a policy. The cache and allocator must describe
        the same pool, which is what bounds how many sequences can run at once.

        @param model: Model to run prefill and decode with.
        @param cache: Paged cache holding every request's keys and values.
        @param allocator: Allocator renting out that cache's blocks. Must be a
            `BlockAllocator` when `reservation_rule` is None, and an extent allocator
            (`ContiguousBlockAllocator` or `BuddyBlockAllocator`) otherwise.
        @param policy: Queue order and preemption rule to schedule by.
        @param max_batch_size: Most requests allowed to run concurrently, which also fixes
            the batch size of the static-batching baseline.
        @param reservation_rule: One of `RESERVATION_RULES`, sizing the contiguous extent
            each request reserves at admission. None selects paged allocation, where a
            sequence grows a block at a time and reserves nothing up front.
        """
        self.model = model
        self.cache = cache
        self.allocator = allocator
        self.policy = policy
        self.max_batch_size = max_batch_size
        self.reservation_rule = reservation_rule
        self.device = cache.device

        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.step_index = 0
        self.preemption_count = 0
        self.kv_utilization_samples: list[float] = []
        self.running_batch_sizes: list[int] = []
        self.occupancy_samples: list[CacheOccupancy] = []
        self.run_start_time = 0.0

    def reservation_tokens_for(self, request: Request) -> int:
        """
        Sizes the contiguous extent this request reserves at admission under the configured
        rule. Only meaningful when a reservation rule is set.

        The rule's `actual_output_length` and `max_new_tokens` arguments receive the same
        value, because this harness replays a trace: a request generates exactly the
        recorded response length, so the length it will reach is known at arrival. That is
        what lets the Oracle and Pow2 baselines be computed at all.

        @param request: Request about to be admitted, or still queued.
        @return: Reservation size in tokens.
        """
        return self.reservation_rule(
            request.prompt_length,
            request.max_new_tokens,
            self.model.config.max_position_embeddings,
            request.max_new_tokens,
        )

    def admission_block_demand(self, request: Request) -> int:
        """
        Blocks this request needs from the pool to be admitted: its whole reservation under
        a contiguous allocator, or just its prompt under paged allocation, where the rest is
        allocated block by block as decode proceeds.

        @param request: Request to size.
        @return: Blocks needed at admission.
        """
        tokens_needed = (
            request.prompt_length
            if self.reservation_rule is None
            else self.reservation_tokens_for(request)
        )
        return -(-tokens_needed // self.allocator.block_size)

    def add_request(self, request: Request) -> None:
        """
        Queues a request, which becomes admissible on the step matching its arrival.

        @param request: Request to enqueue; what it needs at admission must fit the pool on
            its own, or it could never be admitted and the run would not terminate.
        """
        blocks_needed = self.admission_block_demand(request)
        if blocks_needed > self.allocator.num_blocks:
            raise ValueError(
                f"request {request.request_id} needs {blocks_needed} blocks, "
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
        """
        Runs one scheduler iteration: admit, decode one token per running request, sample the
        cache state, then release the blocks of whatever finished.

        The occupancy sample sits between decoding and release on purpose. A request that
        finished on this step still holds its blocks at that point, so the unwritten tail it
        is never going to use is visible as internal fragmentation; after release those bytes
        are indistinguishable from free space.
        """
        if self.policy.admits_continuously or not self.running:
            self.admit_waiting_requests()
        self.decode_running_requests()
        self.occupancy_samples.append(self.measure_occupancy())
        self.retire_finished_requests()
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
        if self.reservation_rule is None:
            block_table = BlockTable(self.allocator)
        else:
            block_table = ContiguousBlockTable(
                self.allocator, reservation_token_count=self.reservation_tokens_for(request)
            )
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

        # Marked, not released: the step's occupancy sample has to see these blocks still
        # held, so release happens after it in `step`.
        for request in self.running:
            if request.is_finished:
                request.state = RequestState.FINISHED

    def measure_occupancy(self) -> CacheOccupancy:
        """
        Samples the KV cache state vector for the current step. External fragmentation is
        measured against the smallest demand actually waiting, which under a contiguous
        allocator is a whole reservation rather than a prompt.

        @return: Occupancy row for this step, in bytes.
        """
        now = self.elapsed_seconds()
        arrived_block_demands = [
            self.admission_block_demand(request)
            for request in self.waiting
            if request.arrival_time <= now
        ]
        return measure_cache_occupancy(
            step_index=self.step_index,
            allocator=self.allocator,
            requests_holding_blocks=self.running,
            waiting_requests=self.waiting,
            bytes_per_entry=self.cache.bytes_per_entry,
            minimum_pending_block_demand=min(arrived_block_demands, default=None),
        )

    def retire_finished_requests(self) -> None:
        """Releases the blocks of every request that generated its full token budget."""
        for request in [request for request in self.running if request.is_finished]:
            self.retire_request(request)

    def preempt_until_step_fits(self) -> None:
        """
        Frees blocks until this step's growth is satisfiable. Only sequences whose context is
        exactly block-aligned need a new block, so the demand is usually far below the batch
        size; victims are chosen by the policy and go back to the queue to be recomputed.

        A contiguous reservation already covers the whole sequence, so decode never asks the
        pool for anything and there is nothing to preempt for. Memory pressure there shows
        up at admission instead, as requests the pool cannot place.
        """
        if self.reservation_rule is not None:
            return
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
