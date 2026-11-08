"""End-to-end paged-attention generation on a TinyLlama-shaped model with random weights.

Prefills a few prompts of different lengths into a shared paged KV cache, then decodes
them together one step at a time, reporting decode throughput and how much of the block
pool the batch actually occupies.
"""
import time

import torch

from paged_attn.kv_cache.block_allocator import BlockAllocator, BlockTable
from paged_attn.kv_cache.paged_cache import build_slot_table
from paged_attn.model.config import TINYLLAMA_1B
from paged_attn.model.transformer import DecodeInput, PagedTransformer, PrefillInput

BLOCK_SIZE = 16
KV_BUDGET_BYTES = 2 * 1024**3
PROMPT_LENGTHS = [512, 300, 64, 129]
DECODE_STEPS = 32
DTYPE = torch.float16


def main() -> None:
    """Prefills the demo prompts into one paged cache, decodes them together, and prints
    decode throughput alongside block-pool occupancy."""
    config = TINYLLAMA_1B
    device = torch.device("cuda")
    torch.manual_seed(0)

    # Build the weights straight on the GPU; they are random, this is a perf harness.
    with device:
        model = PagedTransformer(config).to(DTYPE).eval()

    bytes_per_block = BLOCK_SIZE * config.kv_bytes_per_token(DTYPE.itemsize)
    num_blocks = KV_BUDGET_BYTES // bytes_per_block
    cache = model.new_cache(num_blocks, BLOCK_SIZE, DTYPE, device)
    allocator = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    print(
        f"model: {sum(parameter.numel() for parameter in model.parameters()) / 1e9:.2f}B params {DTYPE}\n"
        f"cache: {num_blocks} blocks x {BLOCK_SIZE} tokens = {cache.total_bytes / 1024**3:.2f} GiB, "
        f"{config.kv_bytes_per_token(DTYPE.itemsize) / 1024:.1f} KiB/token"
    )

    # Prefill: one sequence at a time, each writing its KV into freshly allocated blocks.
    tables, next_tokens = [], []
    with torch.inference_mode():
        for prompt_length in PROMPT_LENGTHS:
            table = BlockTable(allocator)
            table.append_tokens(prompt_length)
            token_ids = torch.randint(0, config.vocab_size, (prompt_length,), device=device)
            positions = torch.arange(prompt_length, device=device)
            attention_input = PrefillInput(
                slot_indices=torch.tensor(table.slot_indices(), device=device), past_length=0
            )
            hidden = model(token_ids, positions, cache, attention_input)
            next_tokens.append(int(model.compute_logits(hidden[-1:]).argmax(-1)))
            tables.append(table)
        torch.cuda.synchronize()

        # Decode: every sequence advances one token per step, through its own block table.
        start = time.perf_counter()
        for _ in range(DECODE_STEPS):
            write_slots = torch.tensor(
                [table.append_tokens(1)[0] for table in tables], device=device
            )
            positions = torch.tensor([table.num_tokens - 1 for table in tables], device=device)
            slot_table, valid_mask = build_slot_table(tables, device)
            attention_input = DecodeInput(
                write_slots=write_slots, slot_table=slot_table, valid_mask=valid_mask
            )
            hidden = model(torch.tensor(next_tokens, device=device), positions, cache, attention_input)
            next_tokens = model.compute_logits(hidden).argmax(-1).tolist()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    tokens_generated = DECODE_STEPS * len(tables)
    wasted_tokens = sum(table.internal_fragmentation_tokens for table in tables)
    print(
        f"decode: {tokens_generated} tokens in {elapsed:.2f}s "
        f"({tokens_generated / elapsed:.1f} tok/s, {len(tables)} seqs, "
        f"{elapsed / DECODE_STEPS * 1e3:.1f} ms/step)\n"
        f"context lengths: {[table.num_tokens for table in tables]}\n"
        f"blocks: {allocator.num_used_blocks}/{num_blocks} used "
        f"({allocator.utilization:.1%}), tail waste {wasted_tokens} tokens\n"
        f"peak GPU alloc: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
    )


if __name__ == "__main__":
    main()
