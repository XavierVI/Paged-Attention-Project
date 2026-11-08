"""Physical KV block pool and per-sequence logical-to-physical block tables (PagedAttention §4.1).

The cache is carved into fixed-size blocks of `block_size` tokens. A sequence owns a
list of physical block identifiers (its block table) and grows by one block at a time,
so the only memory it wastes is the unused tail of its last block -- never a
max-length reservation up front.
"""
from __future__ import annotations


class OutOfBlocksError(RuntimeError):
    """
    Raised when the pool cannot satisfy an allocation, which the scheduler turns into a
    preemption rather than an error.
    """


class BlockAllocator:
    """Fixed pool of physical KV blocks, handed out one block at a time."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """
        Builds a pool of `num_blocks` free blocks, each holding `block_size` tokens.

        @param num_blocks: Number of physical blocks in the pool; fixes the KV memory budget.
        @param block_size: Tokens per block, which sets the granularity of allocation and
            therefore the worst-case tail waste per sequence.
        """
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Used as a stack: the most recently freed block is reused first, which keeps the
        # touched footprint small and makes both allocate and free O(1).
        self._free_block_ids = list(reversed(range(num_blocks)))

    @property
    def num_free_blocks(self) -> int:
        """
        Blocks currently available to hand out.

        @return: Count of free blocks in the pool.
        """
        return len(self._free_block_ids)

    @property
    def num_used_blocks(self) -> int:
        """
        Blocks currently held by some sequence.

        @return: Count of allocated blocks in the pool.
        """
        return self.num_blocks - len(self._free_block_ids)

    @property
    def utilization(self) -> float:
        """
        Share of the pool currently handed out, the headline number for KV memory pressure.

        @return: Allocated blocks divided by pool size, in [0, 1].
        """
        return self.num_used_blocks / self.num_blocks

    def allocate(self) -> int:
        """
        Takes one block off the free stack.

        @return: Identifier of the newly allocated block.
        """
        if not self._free_block_ids:
            raise OutOfBlocksError(f"no free blocks (pool of {self.num_blocks})")
        return self._free_block_ids.pop()

    def free(self, block_id: int) -> None:
        """
        Returns one block to the free stack.

        @param block_id: Identifier of a block the caller is giving up; the caller must not
            reference it afterwards.
        """
        self._free_block_ids.append(block_id)


class BlockTable:
    """
    One sequence's logical-to-physical block mapping plus how many tokens it holds.

    A token's logical index maps to the physical slot
    `block_ids[logical_index // block_size] * block_size + logical_index % block_size`,
    which is the index the KV cache tensors are scattered into and gathered from.
    """

    def __init__(self, allocator: BlockAllocator) -> None:
        """
        Starts an empty block table that draws from, and returns blocks to, `allocator`.

        @param allocator: Pool this sequence allocates from; its block size defines the
            table's slot arithmetic.
        """
        self.allocator = allocator
        self.block_size = allocator.block_size
        self.block_ids: list[int] = []
        self.num_tokens = 0

    @property
    def num_slots(self) -> int:
        """
        Token slots reserved by this sequence, including the unused tail of the last block.

        @return: Number of reserved slots, always a multiple of the block size.
        """
        return len(self.block_ids) * self.block_size

    @property
    def internal_fragmentation_tokens(self) -> int:
        """
        Slots this sequence holds but does not use, the per-sequence tail waste in Figure 2.

        @return: Reserved slots minus tokens held, in tokens.
        """
        return self.num_slots - self.num_tokens

    def append_tokens(self, num_new_tokens: int) -> list[int]:
        """
        Reserves slots for `num_new_tokens` further tokens, allocating blocks only as the
        tokens cross block boundaries, and checks pool capacity before mutating anything so
        a failed growth leaves the sequence untouched for the scheduler to preempt.

        @param num_new_tokens: Tokens to make room for at the end of the sequence.
        @return: Physical slot index per new token, in logical order; raises OutOfBlocksError
            if the pool cannot cover the growth.
        """
        if num_new_tokens < 0:
            raise ValueError("num_new_tokens must be non-negative")
        blocks_after_growth = -(-(self.num_tokens + num_new_tokens) // self.block_size)
        blocks_needed = blocks_after_growth - len(self.block_ids)
        if blocks_needed > self.allocator.num_free_blocks:
            raise OutOfBlocksError(
                f"need {blocks_needed} more blocks, {self.allocator.num_free_blocks} free"
            )

        slot_indices = []
        for _ in range(num_new_tokens):
            offset_in_block = self.num_tokens % self.block_size
            if offset_in_block == 0:
                self.block_ids.append(self.allocator.allocate())
            slot_indices.append(self.block_ids[-1] * self.block_size + offset_in_block)
            self.num_tokens += 1
        return slot_indices

    def slot_indices(self) -> list[int]:
        """
        Resolves every token in the sequence to its physical slot.

        @return: Slot index per token currently held, in logical order.
        """
        return [
            self.block_ids[logical_index // self.block_size] * self.block_size
            + logical_index % self.block_size
            for logical_index in range(self.num_tokens)
        ]

    def free(self) -> None:
        """Returns every block to the pool and resets the table to empty."""
        for block_id in self.block_ids:
            self.allocator.free(block_id)
        self.block_ids = []
        self.num_tokens = 0
