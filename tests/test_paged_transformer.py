"""Prefix consistency: however a sequence is fed in, cached attention must agree."""
import torch

from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable
from paged_attn.kv_cache.paged_cache import build_slot_table
from paged_attn.model.config import ModelConfig
from paged_attn.model.transformer import DecodeInput, PagedTransformer, PrefillInput

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK_SIZE = 4  # small, so a 13-token sequence spans four blocks with a partial tail
TINY_CONFIG = ModelConfig(
    vocab_size=97, hidden_size=64, num_layers=3, num_attention_heads=8,
    num_kv_heads=2, intermediate_size=128, max_position_embeddings=64,
)


def build_model():
    """
    Builds the tiny float32 test model with a fixed seed.

    @return: Model in eval mode on the test device.
    """
    torch.manual_seed(0)
    model = PagedTransformer(TINY_CONFIG).to(DEVICE).to(torch.float32).eval()
    return model


def new_cache_and_allocator(model):
    """
    Pairs a fresh cache with an allocator over the same pool geometry.

    @param model: Model whose head geometry the cache must match.
    @return: Cache and the allocator that rents out its blocks.
    """
    cache = model.new_cache(num_blocks=16, block_size=BLOCK_SIZE, dtype=torch.float32, device=DEVICE)
    return cache, BlockAllocator(num_blocks=cache.num_blocks, block_size=BLOCK_SIZE)


def prefill(model, cache, table, token_ids):
    """
    Runs one prefill chunk for a sequence, extending whatever it already holds.

    @param model: Model to run.
    @param cache: Cache to write into.
    @param table: The sequence's block table, grown by this call.
    @param token_ids: Tokens of this chunk, in order.
    @return: Hidden states of shape (len(token_ids), hidden_size).
    """
    """Run one prefill chunk for a sequence and return hidden states for those tokens."""
    past_length = table.num_tokens
    table.append_tokens(len(token_ids))
    slot_indices = torch.tensor(table.slot_indices(), device=DEVICE)
    positions = torch.arange(past_length, past_length + len(token_ids), device=DEVICE)
    attention_input = PrefillInput(slot_indices=slot_indices, past_length=past_length)
    return model(torch.tensor(token_ids, device=DEVICE), positions, cache, attention_input)


def decode_step(model, cache, tables, token_ids):
    """
    Advances every given sequence by one token in a single batched step.

    @param model: Model to run.
    @param cache: Cache to write into.
    @param tables: Block table per sequence, in batch order.
    @param token_ids: Token to feed each sequence, in the same order as `tables`.
    @return: Hidden states of shape (len(tables), hidden_size).
    """
    """Advance each sequence in `tables` by one token; returns hidden states [num_sequences, hidden]."""
    write_slots = torch.tensor(
        [table.append_tokens(1)[0] for table in tables], device=DEVICE
    )
    positions = torch.tensor([table.num_tokens - 1 for table in tables], device=DEVICE)
    slot_table, valid_mask = build_slot_table(tables, DEVICE)
    attention_input = DecodeInput(write_slots=write_slots, slot_table=slot_table, valid_mask=valid_mask)
    return model(torch.tensor(token_ids, device=DEVICE), positions, cache, attention_input)


def test_incremental_decode_matches_full_prefill():
    """Decoding token by token reproduces a single prefill of the whole sequence."""
    model = build_model()
    token_ids = torch.randint(0, TINY_CONFIG.vocab_size, (13,)).tolist()

    cache, allocator = new_cache_and_allocator(model)
    full_hidden = prefill(model, cache, BlockTable(allocator), token_ids)

    cache, allocator = new_cache_and_allocator(model)
    table = BlockTable(allocator)
    prefill(model, cache, table, token_ids[:5])
    for index in range(5, len(token_ids)):
        decoded_hidden = decode_step(model, cache, [table], [token_ids[index]])
        torch.testing.assert_close(
            decoded_hidden[0], full_hidden[index], atol=2e-4, rtol=1e-3
        )


def test_chunked_prefill_matches_single_prefill():
    """Two prefill chunks reproduce a single prefill of the whole sequence."""
    model = build_model()
    token_ids = torch.randint(0, TINY_CONFIG.vocab_size, (13,)).tolist()

    cache, allocator = new_cache_and_allocator(model)
    full_hidden = prefill(model, cache, BlockTable(allocator), token_ids)

    cache, allocator = new_cache_and_allocator(model)
    table = BlockTable(allocator)
    prefill(model, cache, table, token_ids[:5])
    chunk_hidden = prefill(model, cache, table, token_ids[5:])

    torch.testing.assert_close(chunk_hidden, full_hidden[5:], atol=2e-4, rtol=1e-3)


def test_batched_decode_is_independent_of_batch_composition():
    """A sequence decodes identically whether batched with others or run alone."""
    model = build_model()
    prompts = [
        torch.randint(0, TINY_CONFIG.vocab_size, (9,)).tolist(),
        torch.randint(0, TINY_CONFIG.vocab_size, (3,)).tolist(),
    ]
    next_tokens = [7, 11]

    # Batched: both sequences share one cache and one decode step.
    cache, allocator = new_cache_and_allocator(model)
    tables = [BlockTable(allocator) for _ in prompts]
    for table, prompt in zip(tables, prompts):
        prefill(model, cache, table, prompt)
    batched_hidden = decode_step(model, cache, tables, next_tokens)

    # Alone: each sequence gets its own cache, so padding and neighbours cannot leak in.
    for index, prompt in enumerate(prompts):
        cache, allocator = new_cache_and_allocator(model)
        table = BlockTable(allocator)
        prefill(model, cache, table, prompt)
        alone_hidden = decode_step(model, cache, [table], [next_tokens[index]])
        torch.testing.assert_close(batched_hidden[index], alone_hidden[0], atol=2e-4, rtol=1e-3)
