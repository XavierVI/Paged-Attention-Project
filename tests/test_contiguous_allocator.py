import pytest

from paged_attn.kv_cache.block_allocator import OutOfBlocksError
from paged_attn.kv_cache.contiguous_allocator import (
    RESERVATION_RULES,
    BuddyBlockAllocator,
    ContiguousBlockAllocator,
    ContiguousBlockTable,
)


def test_buddy_rounds_grant_up_to_a_power_of_two():
    """A three-block reservation is granted four blocks, and the extra block is charged to the pool."""
    allocator = BuddyBlockAllocator(num_blocks=8, block_size=4)

    first_block_id, granted_block_count = allocator.allocate_extent(3)
    assert granted_block_count == 4
    assert first_block_id == 0
    assert allocator.num_used_blocks == 4


def test_buddy_grants_self_aligned_extents():
    """Splitting hands out addresses that are multiples of the grant size, not of the request."""
    allocator = BuddyBlockAllocator(num_blocks=8, block_size=4)

    allocator.allocate_extent(1)
    second_block_id, _ = allocator.allocate_extent(2)
    # Block 1 is free, but an order-1 extent must start at an even address.
    assert second_block_id == 2


def test_buddy_cannot_grant_an_extent_its_free_blocks_would_cover():
    """Seven of eight blocks are free, yet no eight-block reservation can be formed."""
    allocator = BuddyBlockAllocator(num_blocks=8, block_size=4)
    allocator.allocate_extent(1)

    assert allocator.num_free_blocks == 7
    assert allocator.largest_grantable_extent_blocks == 4
    assert allocator.free_blocks_outside_runs_of(8) == 7
    assert allocator.free_blocks_outside_runs_of(4) == 3
    with pytest.raises(OutOfBlocksError):
        allocator.allocate_extent(8)


def test_buddy_coalesces_freed_extents():
    """Releasing both halves of an extent restores the pool to one maximal extent."""
    allocator = BuddyBlockAllocator(num_blocks=8, block_size=4)
    first_block_id, first_count = allocator.allocate_extent(2)
    second_block_id, second_count = allocator.allocate_extent(2)

    allocator.free_extent(first_block_id, first_count)
    allocator.free_extent(second_block_id, second_count)
    assert allocator.num_free_blocks == 8
    assert allocator.largest_grantable_extent_blocks == 8


def test_buddy_rejects_a_pool_that_is_not_a_power_of_two():
    """A buddy system halves the pool to reach every order, so the pool size must be a power of two."""
    with pytest.raises(ValueError):
        BuddyBlockAllocator(num_blocks=12, block_size=4)


def test_table_records_the_blocks_the_allocator_actually_granted():
    """Buddy rounding widens the sequence's extent, which shows up as slots past its reservation."""
    allocator = BuddyBlockAllocator(num_blocks=8, block_size=4)
    table = ContiguousBlockTable(allocator, reservation_token_count=10)

    # 10 tokens need 3 blocks, which buddy rounds to 4.
    assert table.block_count == 4
    assert table.num_slots == 16
    assert table.internal_fragmentation_tokens == 6
    assert table.reservation_waste_tokens == 10

    table.append_tokens(10)
    assert table.reservation_waste_tokens == 0
    assert table.slot_indices()[0] == table.first_block_id * 4


def test_first_fit_grants_exactly_what_was_asked():
    """First fit adds no rounding of its own beyond whole blocks, unlike buddy."""
    allocator = ContiguousBlockAllocator(num_blocks=8, block_size=4)

    first_block_id, granted_block_count = allocator.allocate_extent(3)
    assert (first_block_id, granted_block_count) == (0, 3)
    assert allocator.num_used_blocks == 3


def test_reservation_rules_match_the_paper_baselines():
    """Each Orca variant sizes the reservation from a different amount of knowledge."""
    prompt_length, max_new_tokens, model_max_length, actual_output_length = 100, 50, 2048, 20

    sizes = {
        name: rule(prompt_length, max_new_tokens, model_max_length, actual_output_length)
        for name, rule in RESERVATION_RULES.items()
    }
    assert sizes["request-maximum"] == 150
    # Pow2 rounds the output alone to a power of two (20 -> 32) and adds the prompt,
    # so it over-provisions the generated part by at most 2x, as the paper specifies.
    assert sizes["next-power-of-two"] == 132
    assert sizes["model-maximum"] == 2048
    assert sizes["oracle"] == 120
