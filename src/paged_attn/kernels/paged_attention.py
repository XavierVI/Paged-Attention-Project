"""Attention over a paged KV cache: gather by slot index, then attend.

Pure PyTorch, which makes it the correctness reference the Triton decode kernel is
tested against. Grouped-query attention is handled by folding the query heads of each
KV head into a group dimension, so no KV data is ever materialized more than once in
the decode path.
"""
from __future__ import annotations

import math

import torch

from paged_attn.kv_cache.paged_cache import PagedKVCache


def dense_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    causal: bool = False,
    query_offset: int = 0,
) -> torch.Tensor:
    """Reference attention on contiguous tensors.

    query [q_len, num_heads, head_dim], keys/values [kv_len, num_kv_heads, head_dim].
    With `causal`, query row i stands at absolute position `query_offset + i` and may
    only read keys up to that position.
    """
    query_length, num_heads, head_dim = query.shape
    kv_length, num_kv_heads, _ = keys.shape
    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    grouped_query = query.view(query_length, num_kv_heads, group_size, head_dim)
    scores = torch.einsum("qkgd,mkd->kgqm", grouped_query.float(), keys.float()) * scale
    if causal:
        query_positions = torch.arange(query_length, device=query.device) + query_offset
        key_positions = torch.arange(kv_length, device=query.device)
        blocked = key_positions[None, :] > query_positions[:, None]
        scores = scores.masked_fill(blocked, float("-inf"))

    probabilities = torch.softmax(scores, dim=-1)
    attended = torch.einsum("kgqm,mkd->qkgd", probabilities, values.float())
    return attended.reshape(query_length, num_heads, head_dim).to(query.dtype)


def paged_decode_attention(
    query: torch.Tensor,
    cache: PagedKVCache,
    layer_index: int,
    slot_table: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """One decode step for a batch of sequences, reading KV through the block tables.

    query [num_sequences, num_heads, head_dim], slot_table/valid_mask
    [num_sequences, max_context_len] from `build_slot_table`. Every query attends to its
    whole context, so no causal mask is needed -- only the padding mask.

    Flow: gather each sequence's KV rows by slot index, score them against the query with
    the query heads folded into groups per KV head, mask the padded columns, then combine.
    """
    num_sequences, num_heads, head_dim = query.shape
    num_kv_heads = cache.num_kv_heads
    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    flat_slots = slot_table.reshape(-1)
    keys, values = cache.gather(layer_index, flat_slots)
    context_length = slot_table.shape[1]
    keys = keys.view(num_sequences, context_length, num_kv_heads, head_dim)
    values = values.view(num_sequences, context_length, num_kv_heads, head_dim)

    grouped_query = query.view(num_sequences, num_kv_heads, group_size, head_dim)
    scores = torch.einsum("skgd,smkd->skgm", grouped_query.float(), keys.float()) * scale
    scores = scores.masked_fill(~valid_mask[:, None, None, :], float("-inf"))

    probabilities = torch.softmax(scores, dim=-1)
    attended = torch.einsum("skgm,smkd->skgd", probabilities, values.float())
    return attended.reshape(num_sequences, num_heads, head_dim).to(query.dtype)


def paged_prefill_attention(
    query: torch.Tensor,
    cache: PagedKVCache,
    layer_index: int,
    slot_indices: torch.Tensor,
    past_length: int,
) -> torch.Tensor:
    """Prefill (or chunked prefill) for one sequence whose KV already sits in the cache.

    query [query_length, num_heads, head_dim]; `slot_indices` covers the sequence's whole
    context in logical order, of which the last `query_length` entries are these queries.
    `past_length` is how many tokens preceded this chunk, so the causal mask lines up.
    """
    keys, values = cache.gather(layer_index, slot_indices)
    return dense_attention(query, keys, values, causal=True, query_offset=past_length)
