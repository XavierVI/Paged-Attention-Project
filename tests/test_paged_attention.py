import torch

from paged_attn.kernels.paged_attention import dense_attention, paged_decode_attention
from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable
from paged_attn.kv_cache.paged_cache import PagedKVCache, build_slot_table

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_KV_HEADS, GROUP_SIZE, HEAD_DIM = 2, 3, 16
NUM_HEADS = NUM_KV_HEADS * GROUP_SIZE


def make_cache(block_size: int, num_blocks: int = 16) -> PagedKVCache:
    """
    Builds a two-layer float32 cache on the test device.

    @param block_size: Tokens per block.
    @param num_blocks: Blocks in the pool.
    @return: Cache sized for the head geometry these tests share.
    """
    return PagedKVCache(
        num_layers=2,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float32,
        device=DEVICE,
    )


def fill_sequence(cache, allocator, layer_index, length):
    """
    Appends `length` random tokens of keys and values to a fresh sequence.

    @param cache: Cache to write into.
    @param allocator: Pool the new sequence allocates from.
    @param layer_index: Layer to write.
    @param length: Tokens to write.
    @return: The sequence's block table and the raw keys and values written, each of
        shape (length, num_kv_heads, head_dim) in position order.
    """
    """Append `length` random KV tokens to a fresh sequence; return its table and the raw KV."""
    table = BlockTable(allocator)
    slots = torch.tensor(table.append_tokens(length), device=DEVICE)
    keys = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, device=DEVICE)
    values = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, device=DEVICE)
    cache.write(layer_index, keys, values, slots)
    return table, keys, values


def test_write_then_gather_roundtrips_in_logical_order():
    """Keys and values read back in logical order despite physically scattered blocks."""
    block_size = 4
    cache = make_cache(block_size)
    allocator = BlockAllocator(num_blocks=cache.num_blocks, block_size=block_size)
    # A second sequence allocated in between forces non-contiguous blocks for the first.
    table, keys, values = fill_sequence(cache, allocator, 0, 6)
    fill_sequence(cache, allocator, 0, 5)

    gathered_keys, gathered_values = cache.gather(0, torch.tensor(table.slot_indices(), device=DEVICE))
    assert torch.equal(gathered_keys, keys)
    assert torch.equal(gathered_values, values)


def test_paged_decode_matches_dense_attention():
    """Paged decode over a partially filled last block matches dense attention."""
    block_size = 4
    cache = make_cache(block_size)
    allocator = BlockAllocator(num_blocks=cache.num_blocks, block_size=block_size)
    context_length = 7  # not a multiple of block_size, so the last block is partial
    table, keys, values = fill_sequence(cache, allocator, 1, context_length)

    query = torch.randn(1, NUM_HEADS, HEAD_DIM, device=DEVICE)
    slot_table, valid_mask = build_slot_table([table], DEVICE)
    paged_output = paged_decode_attention(query, cache, 1, slot_table, valid_mask)
    expected = dense_attention(query, keys, values)

    torch.testing.assert_close(paged_output, expected, atol=1e-5, rtol=1e-5)


def test_batched_decode_masks_padding_per_sequence():
    """Each row of a mixed-length decode batch matches that sequence attended alone."""
    block_size = 2
    cache = make_cache(block_size, num_blocks=32)
    allocator = BlockAllocator(num_blocks=cache.num_blocks, block_size=block_size)
    lengths = [3, 9, 1]
    sequences = [fill_sequence(cache, allocator, 0, length) for length in lengths]

    queries = torch.randn(len(lengths), NUM_HEADS, HEAD_DIM, device=DEVICE)
    slot_table, valid_mask = build_slot_table([table for table, _, _ in sequences], DEVICE)
    batched_output = paged_decode_attention(queries, cache, 0, slot_table, valid_mask)

    # Each row of the batch must equal what that sequence alone would produce.
    for row, (table, keys, values) in enumerate(sequences):
        expected = dense_attention(queries[row : row + 1], keys, values)
        torch.testing.assert_close(batched_output[row : row + 1], expected, atol=1e-5, rtol=1e-5)


def test_dense_attention_causal_offset_ignores_future_keys():
    """A chunk starting partway through a sequence masks keys past each query position."""
    keys = torch.randn(5, NUM_KV_HEADS, HEAD_DIM, device=DEVICE)
    values = torch.randn(5, NUM_KV_HEADS, HEAD_DIM, device=DEVICE)
    query = torch.randn(2, NUM_HEADS, HEAD_DIM, device=DEVICE)

    # Queries at absolute positions 3 and 4 see keys 0..3 and 0..4; the last key only
    # affects the second query, so zeroing it must leave the first query's output alone.
    full = dense_attention(query, keys, values, causal=True, query_offset=3)
    truncated_keys, truncated_values = keys.clone(), values.clone()
    truncated_keys[4].zero_()
    truncated_values[4].zero_()
    partial = dense_attention(query, truncated_keys, truncated_values, causal=True, query_offset=3)

    torch.testing.assert_close(full[0], partial[0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(full[1], partial[1], atol=1e-4)
