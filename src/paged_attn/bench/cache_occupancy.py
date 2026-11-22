"""Per-step KV cache occupancy, the state vector the experiments measure (docs/experiments.md).

At each scheduler step the cache is partitioned into bytes holding token state, bytes
allocated to a request that will never be written, bytes allocated to a request that may
still be written, and bytes nobody holds. External fragmentation is measured separately
because it describes the *shape* of the unheld bytes rather than a fifth disjoint slice:
it is the subset of free space no pending request can be placed in.

Unwritten bytes inside an allocation are split by the request's write cursor rather than
by its scheduler state. The cursor comes to rest at `Request.final_write_cursor`, a value
fixed when the request arrives, so slots below that index are reserved -- decode will
reach them -- and slots at or above it are internal fragmentation from the moment they
are allocated. Keying off the state instead would call a contiguous reservation's dead
tail "reserved" for the request's whole life and only relabel it on the single step the
request spends in the finished state, which time-averages that waste close to zero.
"""
from __future__ import annotations

from dataclasses import dataclass

from paged_attn.engine.request import Request, RequestState


@dataclass(frozen=True)
class CacheOccupancy:
    """
    One time step's KV cache state, every field in bytes.

    `token_state_bytes`, `internal_fragmentation_bytes`, `reserved_bytes` and `free_bytes`
    partition `capacity_bytes`. `external_fragmentation_bytes` is a subset of `free_bytes`,
    so it is not part of that partition.
    """

    step_index: int
    capacity_bytes: int
    token_state_bytes: int
    internal_fragmentation_bytes: int
    reserved_bytes: int
    external_fragmentation_bytes: int
    free_bytes: int
    running_request_count: int
    waiting_request_count: int

    @property
    def utilization(self) -> float:
        """
        Share of the pool holding live token state, which is the quantity the paper's
        memory-efficiency claim is about.

        @return: Token state bytes divided by capacity, in [0, 1].
        """
        return self.token_state_bytes / self.capacity_bytes


def measure_cache_occupancy(
    step_index: int,
    allocator,
    requests_holding_blocks: list[Request],
    waiting_requests: list[Request],
    bytes_per_entry: int,
    minimum_pending_block_demand: int | None = None,
) -> CacheOccupancy:
    """
    Reads the cache state vector for one step, splitting each allocation into written
    slots, slots the write cursor has yet to reach, and slots it can never reach.

    @param step_index: Scheduler iteration this sample belongs to, zero based.
    @param allocator: Block pool, paged or contiguous. External fragmentation is read from
        `free_blocks_outside_runs_of` when the allocator provides it; a fixed-size pool
        does not, and reports zero.
    @param requests_holding_blocks: Requests whose block table is live, which is the
        engine's running list including any request that finished on this step. Each one
        must still carry the `max_new_tokens` its write cursor stops at.
    @param waiting_requests: Queued requests, counted only for context in the row.
    @param bytes_per_entry: Bytes one token's keys and values occupy across all layers,
        the quantity `ModelConfig.kv_bytes_per_token` computes.
    @param minimum_pending_block_demand: Smallest contiguous run, in blocks, that some
        pending request needs right now. None means no pending demand to measure against,
        which is the only case for a fixed-size pool.
    @return: Occupancy for this step, all byte fields non-negative.
    """
    capacity_bytes = allocator.num_blocks * allocator.block_size * bytes_per_entry

    token_state_bytes = 0
    internal_fragmentation_bytes = 0
    reserved_bytes = 0
    for request in requests_holding_blocks:
        block_table = request.block_table
        written_slots = block_table.num_tokens
        held_slots = block_table.num_slots
        # Clamping to what the request actually holds is what lets one rule serve both
        # allocators. A paged table usually ends below the resting cursor, so none of its
        # slots are dead yet; a contiguous reservation runs far past it.
        writable_slots = min(held_slots, request.final_write_cursor)
        token_state_bytes += written_slots * bytes_per_entry
        reserved_bytes += (writable_slots - written_slots) * bytes_per_entry
        internal_fragmentation_bytes += (held_slots - writable_slots) * bytes_per_entry

    external_fragmentation_bytes = 0
    if minimum_pending_block_demand is not None and hasattr(
        allocator, "free_blocks_outside_runs_of"
    ):
        external_fragmentation_bytes = (
            allocator.free_blocks_outside_runs_of(minimum_pending_block_demand)
            * allocator.block_size
            * bytes_per_entry
        )

    return CacheOccupancy(
        step_index=step_index,
        capacity_bytes=capacity_bytes,
        token_state_bytes=token_state_bytes,
        internal_fragmentation_bytes=internal_fragmentation_bytes,
        reserved_bytes=reserved_bytes,
        external_fragmentation_bytes=external_fragmentation_bytes,
        free_bytes=capacity_bytes
        - token_state_bytes
        - internal_fragmentation_bytes
        - reserved_bytes,
        running_request_count=sum(
            1 for request in requests_holding_blocks if request.state is RequestState.RUNNING
        ),
        waiting_request_count=len(waiting_requests),
    )
