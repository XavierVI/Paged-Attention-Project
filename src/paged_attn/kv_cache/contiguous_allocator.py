"""Contiguous-reservation KV allocation, the pre-PagedAttention baseline (PagedAttention §2, Figure 2).

A sequence reserves one adjacent run of blocks covering its whole possible length at
admission time and never grows. This reproduces the two wastes paged allocation removes:
reserved-but-unwritten slots inside a sequence's own extent, and free runs too short to
admit a waiting sequence.

Two placement policies share one interface. `BuddyBlockAllocator` is the one the paper
assumes for its Orca baselines; `ContiguousBlockAllocator` is first fit, kept because it
separates the waste caused by contiguity alone from the waste buddy rounding adds.
"""
from __future__ import annotations

from paged_attn.kv_cache.block_allocator import OutOfBlocksError


def reservation_tokens_for_request_maximum(prompt_length, max_new_tokens, model_max_length, actual_output_length):
    """
    Reserves the longest length the request could reach, which is what Orca allocates.

    @param prompt_length: Prompt tokens, known at admission.
    @param max_new_tokens: Generation budget for this request.
    @param model_max_length: Unused; present so every reservation rule shares one signature.
    @param actual_output_length: Unused; see above.
    @return: Reservation size in tokens.
    """
    return prompt_length + max_new_tokens


def reservation_tokens_for_next_power_of_two(prompt_length, max_new_tokens, model_max_length, actual_output_length):
    """
    Rounds the output length up to a power of two and adds the prompt, the Orca (Pow2)
    variant the paper measures as a middle ground between per-request and model-wide
    reservation. The rounding applies to the output alone, so the reservation over-provisions
    the generated part by at most 2x: the paper's example reserves 32 output positions for a
    true output length of 25.

    @param prompt_length: Prompt tokens, known at admission.
    @param max_new_tokens: Unused; present so every reservation rule shares one signature.
    @param model_max_length: Unused; see above.
    @param actual_output_length: Tokens this request will actually generate, which is the
        quantity the paper assumes is known to within a factor of two.
    @return: Reservation size in tokens: the prompt plus a power of two.
    """
    output_reservation = 1
    while output_reservation < actual_output_length:
        output_reservation *= 2
    return prompt_length + output_reservation


def reservation_tokens_for_model_maximum(prompt_length, max_new_tokens, model_max_length, actual_output_length):
    """
    Reserves the model's full context window regardless of the request, which is what
    FasterTransformer does and the paper's worst utilization case.

    @param prompt_length: Unused; present so every reservation rule shares one signature.
    @param max_new_tokens: Unused; see above.
    @param model_max_length: Context window of the model in tokens.
    @param actual_output_length: Unused; see above.
    @return: Reservation size in tokens.
    """
    return model_max_length


def reservation_tokens_for_oracle(prompt_length, max_new_tokens, model_max_length, actual_output_length):
    """
    Reserves exactly the length the sequence will reach, using output length that no real
    scheduler knows in advance. This is the upper bound on contiguous allocation and
    isolates reservation waste from internal fragmentation.

    @param prompt_length: Prompt tokens, known at admission.
    @param max_new_tokens: Unused; present so every reservation rule shares one signature.
    @param model_max_length: Unused; see above.
    @param actual_output_length: Tokens this request will actually generate.
    @return: Reservation size in tokens.
    """
    return prompt_length + actual_output_length


RESERVATION_RULES = {
    "request-maximum": reservation_tokens_for_request_maximum,
    "next-power-of-two": reservation_tokens_for_next_power_of_two,
    "model-maximum": reservation_tokens_for_model_maximum,
    "oracle": reservation_tokens_for_oracle,
}


class ContiguousBlockAllocator:
    """
    Fixed pool of KV blocks handed out as adjacent runs, placed first fit.

    First fit over a free map is what makes external fragmentation observable: freeing a
    short sequence between two long ones leaves a run that only a short reservation can
    use. The pool keeps the same block granularity as `BlockAllocator` so both share one
    `PagedKVCache` and one set of attention kernels.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """
        Builds a pool of `num_blocks` adjacent free blocks of `block_size` tokens each.

        @param num_blocks: Blocks in the pool; fixes the KV memory budget.
        @param block_size: Tokens per block, the unit a reservation is rounded up to.
        """
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._block_is_free = [True] * num_blocks

    @property
    def num_free_blocks(self) -> int:
        """
        Blocks not currently part of any reservation.

        @return: Count of free blocks, whether or not they are adjacent.
        """
        return sum(self._block_is_free)

    @property
    def num_used_blocks(self) -> int:
        """
        Blocks currently inside some sequence's reservation.

        @return: Count of reserved blocks.
        """
        return self.num_blocks - self.num_free_blocks

    @property
    def utilization(self) -> float:
        """
        Share of the pool currently inside some reservation. Counts blocks handed out, not
        blocks written, so for this allocator it runs far ahead of the share holding token
        state; the occupancy series is what separates the two.

        @return: Reserved blocks divided by pool size, in [0, 1].
        """
        return self.num_used_blocks / self.num_blocks

    @property
    def largest_free_run_blocks(self) -> int:
        """
        Length of the longest adjacent free run, the largest reservation the pool can still
        admit.

        @return: Longest run of free blocks, in blocks.
        """
        longest_run = 0
        current_run = 0
        for block_is_free in self._block_is_free:
            current_run = current_run + 1 if block_is_free else 0
            longest_run = max(longest_run, current_run)
        return longest_run

    def free_blocks_outside_runs_of(self, minimum_run_blocks: int) -> int:
        """
        Counts free blocks sitting in runs too short to hold a reservation of
        `minimum_run_blocks`, which is this pool's external fragmentation against a
        specific pending request.

        @param minimum_run_blocks: Reservation size to measure against, in blocks.
        @return: Free blocks that cannot serve that reservation, in blocks.
        """
        unusable_blocks = 0
        current_run = 0
        for block_is_free in self._block_is_free + [False]:
            if block_is_free:
                current_run += 1
                continue
            if current_run < minimum_run_blocks:
                unusable_blocks += current_run
            current_run = 0
        return unusable_blocks

    def allocate_extent(self, block_count: int) -> tuple[int, int]:
        """
        Reserves `block_count` adjacent blocks at the lowest address that fits them.

        @param block_count: Blocks to reserve; must be positive.
        @return: First block of the run and the blocks actually granted, which for first fit
            is exactly `block_count`; raises OutOfBlocksError when no run that long is free.
        """
        if block_count <= 0:
            raise ValueError("block_count must be positive")
        current_run_start = 0
        current_run = 0
        for block_id, block_is_free in enumerate(self._block_is_free):
            if not block_is_free:
                current_run = 0
                current_run_start = block_id + 1
                continue
            current_run += 1
            if current_run == block_count:
                for reserved_block_id in range(current_run_start, current_run_start + block_count):
                    self._block_is_free[reserved_block_id] = False
                return current_run_start, block_count
        raise OutOfBlocksError(
            f"no free run of {block_count} blocks "
            f"(largest is {self.largest_free_run_blocks}, {self.num_free_blocks} free)"
        )

    def free_extent(self, first_block_id: int, block_count: int) -> None:
        """
        Returns an adjacent run to the pool.

        @param first_block_id: First block of the run being given up.
        @param block_count: Length of the run in blocks.
        """
        for block_id in range(first_block_id, first_block_id + block_count):
            self._block_is_free[block_id] = True


class BuddyBlockAllocator:
    """
    Block pool handed out as power-of-two sized, self-aligned runs, which is the allocation
    algorithm the PagedAttention paper assumes for its Orca baselines (§6.1).

    A request for n blocks is granted the next power of two at or above n, placed at an
    address that is a multiple of that grant. Both roundings are what makes buddy external
    fragmentation different in kind from first fit's: the pool can hold far more free blocks
    than a reservation needs and still be unable to grant it, because every free extent of
    the required order has been split. Freed extents coalesce with their buddy, so the free
    lists always hold maximal extents.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """
        Builds a pool of `num_blocks` blocks of `block_size` tokens each, initially one
        single free extent.

        @param num_blocks: Blocks in the pool; fixes the KV memory budget and must be a
            power of two, since a buddy system halves the pool to reach every other order.
        @param block_size: Tokens per block, the unit a reservation is rounded up to before
            buddy rounding applies.
        """
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        if num_blocks & (num_blocks - 1):
            raise ValueError(f"num_blocks must be a power of two, got {num_blocks}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.maximum_order = (num_blocks - 1).bit_length()
        self._free_extent_starts_by_order: list[set[int]] = [
            set() for _ in range(self.maximum_order + 1)
        ]
        self._free_extent_starts_by_order[self.maximum_order].add(0)
        self._free_block_count = num_blocks

    @property
    def num_free_blocks(self) -> int:
        """
        Blocks not currently part of any granted extent.

        @return: Count of free blocks, whether or not any single extent can be granted.
        """
        return self._free_block_count

    @property
    def num_used_blocks(self) -> int:
        """
        Blocks currently inside some sequence's granted extent, including the blocks buddy
        rounding added beyond what the sequence asked for.

        @return: Count of granted blocks.
        """
        return self.num_blocks - self._free_block_count

    @property
    def largest_grantable_extent_blocks(self) -> int:
        """
        Size of the largest extent the pool can still grant, which for a buddy system is the
        highest order holding a free extent rather than the longest adjacent free run.

        @return: Largest grantable extent in blocks, or 0 when the pool is full.
        """
        for order in range(self.maximum_order, -1, -1):
            if self._free_extent_starts_by_order[order]:
                return 1 << order
        return 0

    @property
    def utilization(self) -> float:
        """
        Share of the pool currently granted, including the blocks buddy rounding added
        beyond what any sequence asked for. Counts blocks handed out, not blocks written.

        @return: Granted blocks divided by pool size, in [0, 1].
        """
        return self.num_used_blocks / self.num_blocks

    def free_blocks_outside_runs_of(self, minimum_run_blocks: int) -> int:
        """
        Counts free blocks the allocator cannot use to grant a reservation of
        `minimum_run_blocks`, which is this pool's external fragmentation against a specific
        pending request. Free extents coalesce on release, so every free extent below the
        required order is permanently unusable for that request.

        @param minimum_run_blocks: Reservation size to measure against, in blocks.
        @return: Free blocks that cannot serve that reservation, in blocks.
        """
        required_order = self._order_for_block_count(minimum_run_blocks)
        return sum(
            len(self._free_extent_starts_by_order[order]) << order
            for order in range(min(required_order, self.maximum_order + 1))
        )

    def allocate_extent(self, block_count: int) -> tuple[int, int]:
        """
        Grants the smallest power-of-two extent that covers `block_count`, splitting a larger
        free extent in half repeatedly when no extent of that order is free.

        @param block_count: Blocks to reserve; must be positive.
        @return: First block of the extent and the blocks actually granted, which is
            `block_count` rounded up to a power of two; raises OutOfBlocksError when no
            extent of that order can be formed.
        """
        if block_count <= 0:
            raise ValueError("block_count must be positive")
        required_order = self._order_for_block_count(block_count)
        if required_order > self.maximum_order:
            raise ValueError(
                f"reservation of {block_count} blocks exceeds the {self.num_blocks}-block pool"
            )

        splittable_order = next(
            (
                order
                for order in range(required_order, self.maximum_order + 1)
                if self._free_extent_starts_by_order[order]
            ),
            None,
        )
        if splittable_order is None:
            raise OutOfBlocksError(
                f"no free extent of {1 << required_order} blocks "
                f"(largest grantable is {self.largest_grantable_extent_blocks}, "
                f"{self._free_block_count} free)"
            )

        # Take the lowest address so placement is deterministic across runs and seeds.
        first_block_id = min(self._free_extent_starts_by_order[splittable_order])
        self._free_extent_starts_by_order[splittable_order].discard(first_block_id)
        for order in range(splittable_order, required_order, -1):
            buddy_start = first_block_id + (1 << (order - 1))
            self._free_extent_starts_by_order[order - 1].add(buddy_start)

        granted_block_count = 1 << required_order
        self._free_block_count -= granted_block_count
        return first_block_id, granted_block_count

    def free_extent(self, first_block_id: int, block_count: int) -> None:
        """
        Returns a granted extent to the pool and merges it with its buddy for as long as the
        buddy is also free, so the free lists never hold two halves of one larger extent.

        @param first_block_id: First block of the extent being given up.
        @param block_count: Size of the extent as the allocator granted it, a power of two.
        """
        order = self._order_for_block_count(block_count)
        self._free_block_count += 1 << order
        while order < self.maximum_order:
            buddy_start = first_block_id ^ (1 << order)
            if buddy_start not in self._free_extent_starts_by_order[order]:
                break
            self._free_extent_starts_by_order[order].discard(buddy_start)
            first_block_id = min(first_block_id, buddy_start)
            order += 1
        self._free_extent_starts_by_order[order].add(first_block_id)

    def _order_for_block_count(self, block_count: int) -> int:
        """
        Finds the buddy order whose extent size covers `block_count`.

        @param block_count: Blocks needed; must be positive.
        @return: Order such that 2 ** order is the smallest power of two at or above
            `block_count`.
        """
        return (block_count - 1).bit_length()


class ContiguousBlockTable:
    """
    One sequence's reservation over an adjacent block run, exposing the same slot
    arithmetic as `BlockTable` so the engine and kernels do not know which allocator is in
    use.

    The reservation is taken in full at construction and never grows, so `append_tokens`
    only advances the write cursor. Slots are `first_block_id * block_size + logical_index`
    because the run is adjacent, which is the property the paged version gives up.
    """

    def __init__(
        self,
        allocator: ContiguousBlockAllocator | BuddyBlockAllocator,
        reservation_token_count: int,
    ) -> None:
        """
        Reserves enough adjacent blocks to cover `reservation_token_count` tokens.

        @param allocator: Pool to reserve from; it may grant more blocks than asked for, and
            `block_count` records what it actually granted.
        @param reservation_token_count: Tokens this sequence may ever hold; rounded up to a
            whole number of blocks. Raises OutOfBlocksError if no run is long enough.
        """
        if reservation_token_count <= 0:
            raise ValueError("reservation_token_count must be positive")
        self.allocator = allocator
        self.block_size = allocator.block_size
        self.reservation_token_count = reservation_token_count
        requested_block_count = -(-reservation_token_count // self.block_size)
        self.first_block_id, self.block_count = allocator.allocate_extent(requested_block_count)
        self.block_ids = list(range(self.first_block_id, self.first_block_id + self.block_count))
        self.num_tokens = 0

    @property
    def num_slots(self) -> int:
        """
        Token slots held by this sequence, including every unwritten slot in its reservation.

        @return: Reserved slots, a multiple of the block size.
        """
        return self.block_count * self.block_size

    @property
    def internal_fragmentation_tokens(self) -> int:
        """
        Slots inside the reservation that the sequence can never use, because they lie past
        the length it will actually reach. Reported separately from reservation waste, which
        is slots it has not written yet but still might.

        @return: Slots past the reservation request, in tokens.
        """
        return self.num_slots - self.reservation_token_count

    @property
    def reservation_waste_tokens(self) -> int:
        """
        Slots reserved for tokens not yet written, the "reserved" band in Figure 2.

        @return: Reservation size minus tokens held, in tokens.
        """
        return self.reservation_token_count - self.num_tokens

    def append_tokens(self, num_new_tokens: int) -> list[int]:
        """
        Advances the write cursor by `num_new_tokens` without allocating, since the whole
        extent is already held.

        @param num_new_tokens: Tokens to make room for at the end of the sequence.
        @return: Physical slot index per new token, in logical order; raises
            OutOfBlocksError if the sequence would pass its reservation.
        """
        if num_new_tokens < 0:
            raise ValueError("num_new_tokens must be non-negative")
        if self.num_tokens + num_new_tokens > self.num_slots:
            raise OutOfBlocksError(
                f"sequence would exceed its {self.num_slots}-slot reservation"
            )
        base_slot = self.first_block_id * self.block_size
        slot_indices = [
            base_slot + logical_index
            for logical_index in range(self.num_tokens, self.num_tokens + num_new_tokens)
        ]
        self.num_tokens += num_new_tokens
        return slot_indices

    def slot_indices(self) -> list[int]:
        """
        Resolves every token in the sequence to its physical slot.

        @return: Slot index per token currently held, in logical order.
        """
        base_slot = self.first_block_id * self.block_size
        return [base_slot + logical_index for logical_index in range(self.num_tokens)]

    def free(self) -> None:
        """Returns the whole reservation to the pool and resets the table to empty."""
        self.allocator.free_extent(self.first_block_id, self.block_count)
        self.block_ids = []
        self.num_tokens = 0
