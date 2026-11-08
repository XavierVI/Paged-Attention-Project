import pytest

from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable, OutOfBlocksError


def test_sequence_grows_one_block_at_a_time():
    """A sequence allocates a block only when its tokens cross a block boundary."""
    allocator = BlockAllocator(num_blocks=8, block_size=4)
    table = BlockTable(allocator)

    table.append_tokens(5)  # 5 tokens -> 2 blocks, 3 slots of tail waste
    assert len(table.block_ids) == 2
    assert table.num_slots == 8
    assert table.internal_fragmentation_tokens == 3
    assert allocator.num_used_blocks == 2

    table.append_tokens(3)  # fills the second block exactly, no new block
    assert len(table.block_ids) == 2
    assert table.internal_fragmentation_tokens == 0


def test_slot_indices_follow_logical_order():
    """Logical token order is preserved even when another sequence takes the blocks in between."""
    allocator = BlockAllocator(num_blocks=4, block_size=2)
    first, second = BlockTable(allocator), BlockTable(allocator)
    # Interleaved growth gives the two sequences non-adjacent physical blocks.
    first.append_tokens(2)
    second.append_tokens(2)
    first.append_tokens(1)

    expected = [
        first.block_ids[0] * 2 + 0,
        first.block_ids[0] * 2 + 1,
        first.block_ids[1] * 2 + 0,
    ]
    assert first.slot_indices() == expected
    assert len(set(first.slot_indices()) & set(second.slot_indices())) == 0


def test_failed_append_leaves_sequence_untouched():
    """An append the pool cannot cover raises and changes neither the sequence nor the pool."""
    allocator = BlockAllocator(num_blocks=2, block_size=4)
    table = BlockTable(allocator)
    table.append_tokens(4)

    with pytest.raises(OutOfBlocksError):
        table.append_tokens(100)
    assert table.num_tokens == 4
    assert allocator.num_free_blocks == 1


def test_free_returns_blocks_to_the_pool():
    """Freeing a table returns every block it held and empties the table."""
    allocator = BlockAllocator(num_blocks=4, block_size=2)
    table = BlockTable(allocator)
    table.append_tokens(4)
    assert allocator.num_free_blocks == 2

    table.free()
    assert allocator.num_free_blocks == 4
    assert allocator.utilization == 0.0
    assert table.num_tokens == 0
