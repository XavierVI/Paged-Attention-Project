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
        @return: Run configuration as produced by `describe_run`.
        """
        self.run_start_time = time.perf_counter()
        while self.waiting or self.running:
            if self.step_index >= max_steps:
                raise RuntimeError(f"exceeded {max_steps} steps with work outstanding")
            self.wait_for_next_arrival()
            self.step()
        return self.describe_run()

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
            if not self.admission_leaves_room_to_decode(request):
                return
            try:
                self.prefill_request(request)
            except OutOfBlocksError:
                return

    def admission_leaves_room_to_decode(self, request: Request) -> bool:
        """
        Decides whether admitting this request would leave the pool able to grow every
        running sequence by one block on the next step. Filling the pool to the last block
        instead makes the engine thrash: decode immediately preempts to find room, the
        freed blocks let the victim straight back in on the following step because its
        arrival time still puts it at the head of the queue, and the cycle repeats. A
        saturated 256-request trace preempted over a million times without this check.

        A contiguous reservation already covers its sequence's whole length, so decode
        never asks the pool for anything and no headroom is needed.

        @param request: Request the scheduler is considering admitting.
        @return: True if admission is safe, False if it would consume the decode headroom.
        """
        if self.reservation_rule is not None:
            return True
        blocks_left = self.allocator.num_free_blocks - self.admission_block_demand(request)
        return blocks_left >= len(self.running) + 1

    def prefill_request(self, request: Request) -> None:
        """
        Admits one request by caching its whole context in a single prefill, which on a
        re-admission after preemption is the recompute cost the policy comparison is about.
        Raises OutOfBlocksError without touching the request if the pool cannot hold it.

        @param request: Waiting request to admit. On return its `admission_time` precedes
            the time of its first token, which is what keeps every stored latency positive.
        """
        token_ids = request.cached_token_ids()
        if self.reservation_rule is None:
            block_table = BlockTable(self.allocator)
        else:
            block_table = ContiguousBlockTable(
                self.allocator, reservation_token_count=self.reservation_tokens_for(request)
            )
        slot_indices = block_table.append_tokens(len(token_ids))

        # Stamped here, after the allocation that can still fail and before the forward
        # pass. Admission is when the request leaves the queue, so queue delay stays pure
        # waiting and the prefill shows up in the gap to the first token instead. Stamping
        # it after the forward pass put admission a few microseconds past the first token
        # and made time-to-first-token negative.
        request.admission_time = self.elapsed_seconds()
        request.admission_step = self.step_index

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
        # Only arrived requests are queued. The rest of `self.waiting` has not appeared
        # yet under the open-loop arrival process, and counting it as queue depth would
        # report the whole remaining workload as waiting on the first step.
        queued_requests = [
            request for request in self.waiting if request.arrival_time <= now
        ]
        block_demands = [self.admission_block_demand(request) for request in queued_requests]
        return measure_cache_occupancy(
            step_index=self.step_index,
            elapsed_seconds=now,
            allocator=self.allocator,
            requests_holding_blocks=self.running,
            queued_requests=queued_requests,
            bytes_per_entry=self.cache.bytes_per_entry,
            minimum_pending_block_demand=min(block_demands, default=None),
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

    def collect_request_rows(self) -> list[dict]:
        """
        Builds one row per finished request, holding the raw clock readings and counters for
        that request. Every latency is a difference between two of these timestamps and is
        left for the reader to take: nothing here is averaged or ranked.

        @return: Row per request in request-id order. All times are seconds from the start
            of the run, on the same clock as the occupancy series.
        """
        return [
            {
                "request_id": request.request_id,
                "prompt_length": request.prompt_length,
                "max_new_tokens": request.max_new_tokens,
                "final_write_cursor": request.final_write_cursor,
                "arrival_time_s": request.arrival_time,
                "admission_time_s": request.admission_time,
                "first_token_time_s": request.token_times[0] if request.token_times else None,
                "finish_time_s": request.finish_time,
                "admission_step": request.admission_step,
                "preemptions": request.preemption_count,
                "recomputed_tokens": request.recomputed_token_count,
            }
            for request in sorted(self.finished, key=lambda finished: finished.request_id)
        ]

    def collect_token_rows(self) -> list[dict]:
        """
        Builds one row per generated token, which is the raw series every inter-token
        latency is derived from. Storing the arrival time of each token rather than a mean
        and a percentile is what lets the gap distribution be recovered later.

        @return: Row per generated token, ordered by request then token index. `token_index`
            is zero based, so index 0 is the token produced by prefill.
        """
        return [
            {
                "request_id": request.request_id,
                "token_index": token_index,
                "token_time_s": token_time,
            }
            for request in sorted(self.finished, key=lambda finished: finished.request_id)
            for token_index, token_time in enumerate(request.token_times)
        ]

    def describe_run(self) -> dict:
        """
        Reports the run's configuration and extent. Holds no measurement that could be
        derived from the per-step or per-request rows, so that the stored data has exactly
        one source for every quantity.

        @return: Row with the policy, pool geometry, concurrency cap, how the engine handed
            out memory, and how far the run got.
        """
        return {
            "policy": self.policy.name,
            "num_blocks": self.allocator.num_blocks,
            "block_size": self.allocator.block_size,
            "max_batch_size": self.max_batch_size,
            "reservation_rule": (
                None if self.reservation_rule is None else self.reservation_rule.__name__
            ),
            "steps": self.step_index,
            "wall_seconds": self.elapsed_seconds(),
        }
