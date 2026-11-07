"""Physical KV cache tensors addressed by block-table slot indices."""
from __future__ import annotations

import torch

from paged_attn.kv_cache.block_allocator import BlockTable


class PagedKVCache:
    """Per-layer K and V tensors shaped [num_blocks, block_size, num_kv_heads, head_dim].

    The block dimension is only a view: slots are contiguous in memory in slot-index
    order, so a block's tokens sit next to each other and a kernel reading one block
    reads one contiguous run. All reads and writes go through flat [num_slots, ...]
    views so a list of slot indices is enough to address any set of tokens.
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
        # Flat views over the same storage: [num_layers, num_blocks * block_size, heads, dim].
        flat_shape = (num_layers, num_blocks * block_size, num_kv_heads, head_dim)
        self.key_slots = self.key_cache.view(flat_shape)
        self.value_slots = self.value_cache.view(flat_shape)

    @property
    def total_bytes(self) -> int:
        return self.key_cache.numel() * self.key_cache.element_size() * 2

    def write(
        self,
        layer_index: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> None:
        """Scatter new K/V ([num_tokens, num_kv_heads, head_dim]) into the given slots."""
        self.key_slots[layer_index].index_copy_(0, slot_indices, keys.to(self.dtype))
        self.value_slots[layer_index].index_copy_(0, slot_indices, values.to(self.dtype))

    def gather(self, layer_index: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K/V for the given slots, preserving the order of `slot_indices`."""
        return (
            self.key_slots[layer_index].index_select(0, slot_indices),
            self.value_slots[layer_index].index_select(0, slot_indices),
        )


def build_slot_table(
    block_tables: list[BlockTable],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack several sequences' slot indices into one padded tensor for batched decode.

    Flow: find the longest sequence, lay each sequence's slot indices into a row padded
    with slot 0, and return a boolean mask marking which entries are real tokens. The
    padded reads are harmless because the mask drops them before the softmax.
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
