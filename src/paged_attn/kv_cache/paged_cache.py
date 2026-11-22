"""Physical KV cache tensors addressed by block-table slot indices."""
from __future__ import annotations

import torch

from paged_attn.kv_cache.block_allocator import BlockTable


class PagedKVCache:
    """
    Per-layer key and value tensors of shape
    (num_layers, num_blocks, block_size, num_kv_heads, head_dim).

    The block dimension is only a view: slots are contiguous in memory in slot-index
    order, so one block's tokens sit next to each other and a kernel reading a block
    reads one contiguous run. All reads and writes go through flat
    (num_layers, num_blocks * block_size, num_kv_heads, head_dim) views, so a list of
    slot indices is enough to address any set of tokens.
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cuda",
    ) -> None:
        """
        Allocates the whole KV budget up front as two dense tensors, one for keys and one
        for values, which the block allocator then rents out slot by slot.

        @param num_layers: Decoder layers, each with its own independent slot space.
        @param num_blocks: Blocks in the pool; must match the allocator sharing this cache.
        @param block_size: Tokens per block; must match the allocator sharing this cache.
        @param num_kv_heads: Key/value heads per layer, after grouped-query sharing.
        @param head_dim: Channels per head.
        @param dtype: Element type of the cached keys and values, typically float16.
        @param device: Device the cache lives on.
        """
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        blocked_shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.key_cache = torch.zeros(blocked_shape, dtype=dtype, device=self.device)
        self.value_cache = torch.zeros(blocked_shape, dtype=dtype, device=self.device)
        flat_shape = (num_layers, num_blocks * block_size, num_kv_heads, head_dim)
        self.key_slots = self.key_cache.view(flat_shape)
        self.value_slots = self.value_cache.view(flat_shape)

    @property
    def bytes_per_entry(self) -> int:
        """
        Bytes one token's keys and values occupy across every layer, the quantity
        docs/experiments.md calls C. One slot of the cache holds exactly this much.

        @return: Bytes per KV cache entry.
        """
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * self.key_cache.element_size()
        )

    @property
    def total_bytes(self) -> int:
        """
        Memory the cache occupies, counting both the key and the value tensor.

        @return: Total resident bytes of the KV cache.
        """
        return self.key_cache.numel() * self.key_cache.element_size() * 2

    def write(
        self,
        layer_index: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> None:
        """
        Scatters one step's keys and values into the slots their sequences have reserved.

        @param layer_index: Decoder layer being written.
        @param keys: Keys of shape (num_tokens, num_kv_heads, head_dim), already rotated.
        @param values: Values of shape (num_tokens, num_kv_heads, head_dim).
        @param slot_indices: Destination slot per token, shape (num_tokens,), same order as
            `keys` and `values`.
        """
        self.key_slots[layer_index].index_copy_(0, slot_indices, keys.to(self.dtype))
        self.value_slots[layer_index].index_copy_(0, slot_indices, values.to(self.dtype))

    def gather(
        self, layer_index: int, slot_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Reads keys and values back out of arbitrary slots, which is how attention follows a
        block table through physically scattered memory.

        @param layer_index: Decoder layer being read.
        @param slot_indices: Slots to read, shape (num_tokens,); the output preserves this order.
        @return: Keys and values, each of shape (num_tokens, num_kv_heads, head_dim).
        """
        return (
            self.key_slots[layer_index].index_select(0, slot_indices),
            self.value_slots[layer_index].index_select(0, slot_indices),
        )


def build_slot_table(
    block_tables: list[BlockTable],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Packs several sequences' slot indices into one padded table for a batched decode step,
    padding short rows with slot 0 and marking the real entries so the softmax can drop the
    padded columns.

    @param block_tables: Block table per sequence in the decode batch, in batch order.
    @param device: Device to place the returned tensors on.
    @return: Slot table and boolean validity mask, both of shape
        (num_sequences, max_context_length), where the mask is True for real tokens.
    """
    sequence_lengths = [table.num_tokens for table in block_tables]
    max_length = max(sequence_lengths)
    slot_table = torch.zeros((len(block_tables), max_length), dtype=torch.long)
    valid_mask = torch.zeros((len(block_tables), max_length), dtype=torch.bool)
    for row, table in enumerate(block_tables):
        slots = table.slot_indices()
        slot_table[row, : len(slots)] = torch.tensor(slots, dtype=torch.long)
        valid_mask[row, : len(slots)] = True
    return slot_table.to(device), valid_mask.to(device)
