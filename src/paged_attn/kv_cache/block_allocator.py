"""Physical KV block pool and per-sequence logical->physical block tables (PagedAttention §4.1).

The cache is carved into fixed-size blocks of `block_size` tokens. A sequence owns a
list of physical block ids (its block table) and grows by one block at a time, so the
only memory it wastes is the unused tail of its last block -- never a max-length
reservation up front.
"""
from __future__ import annotations


class OutOfBlocksError(RuntimeError):
    """The pool cannot satisfy an allocation. The scheduler turns this into a preemption."""


class BlockAllocator:
    """Fixed pool of physical KV blocks, handed out one at a time."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Used as a stack: the most recently freed block is reused first, which keeps the
        # touched footprint small and makes both allocate and free O(1).
        self._free_block_ids = list(reversed(range(num_blocks)))

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_block_ids)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_block_ids)

    @property
    def utilization(self) -> float:
        """Fraction of the pool currently handed out."""
        return self.num_used_blocks / self.num_blocks

    def allocate(self) -> int:
        if not self._free_block_ids:
            raise OutOfBlocksError(f"no free blocks (pool of {self.num_blocks})")
        return self._free_block_ids.pop()

    def free(self, block_id: int) -> None:
        self._free_block_ids.append(block_id)


class BlockTable:
    """One sequence's logical->physical block mapping plus how many tokens it holds.

    A token's logical index maps to the physical slot
    `block_ids[logical // block_size] * block_size + logical % block_size`,
    which is the index the KV cache tensors are scattered into and gathered from.
    """

    def __init__(self, allocator: BlockAllocator) -> None:
        self.allocator = allocator
        self.block_size = allocator.block_size
        self.block_ids: list[int] = []
        self.num_tokens = 0

    @property
    def num_slots(self) -> int:
        """Token slots reserved, including the unused tail of the last block."""
        return len(self.block_ids) * self.block_size

    @property
    def internal_fragmentation_tokens(self) -> int:
        return self.num_slots - self.num_tokens

    def append_tokens(self, num_new_tokens: int) -> list[int]:
        """Reserve slots for `num_new_tokens` more tokens and return their physical slot indices.

        Flow: work out how many new blocks the growth needs, bail out before touching any
        state if the pool cannot cover it (so a failed append leaves the sequence intact for
        the scheduler to preempt), then allocate and hand back one slot index per token.
        """
        if num_new_tokens < 0:
            raise ValueError("num_new_tokens must be non-negative")
        blocks_after = -(-(self.num_tokens + num_new_tokens) // self.block_size)  # ceil div
        blocks_needed = blocks_after - len(self.block_ids)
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
        """Physical slot index of every token currently in the sequence, in logical order."""
        return [
            self.block_ids[logical_index // self.block_size] * self.block_size
            + logical_index % self.block_size
            for logical_index in range(self.num_tokens)
        ]

    def free(self) -> None:
        """Return every block to the pool and reset the table."""
        for block_id in self.block_ids:
            self.allocator.free(block_id)
        self.block_ids = []
        self.num_tokens = 0
