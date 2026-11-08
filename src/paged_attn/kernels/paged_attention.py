"""Attention over a paged KV cache: gather by slot index, then attend.

Pure PyTorch, which makes it the correctness reference a Triton decode kernel would be
tested against. Grouped-query attention is handled by folding the query heads of each
key/value head into a group dimension, so cached data is never materialized twice.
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
    """
    Reference scaled dot-product attention on contiguous tensors, with query heads grouped
    per key/value head for grouped-query attention.

    @param query: Queries of shape (query_length, num_heads, head_dim).
    @param keys: Keys of shape (kv_length, num_kv_heads, head_dim), in position order.
    @param values: Values of shape (kv_length, num_kv_heads, head_dim), in position order.
    @param causal: Whether to mask keys that lie after a query's absolute position.
    @param query_offset: Absolute position of the first query, so a chunk of tokens starting
        partway through a sequence masks against the right keys.
    @return: Attention output of shape (query_length, num_heads, head_dim), in the query dtype.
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
    """
    Runs one decode step for a batch of sequences, gathering each sequence's context out of
    the cache by slot index and scoring it against that sequence's single query. Every query
    sees its whole context, so only the padding mask is applied, not a causal one.

    @param query: One query per sequence, shape (num_sequences, num_heads, head_dim).
    @param cache: Cache holding the sequences' keys and values.
    @param layer_index: Decoder layer being computed.
    @param slot_table: Padded slot indices of shape (num_sequences, max_context_length) from
        `build_slot_table`, in position order per row.
    @param valid_mask: Boolean mask of the same shape, True where the slot is a real token.
    @return: Attention output of shape (num_sequences, num_heads, head_dim), in the query dtype.
    """
    num_sequences, num_heads, head_dim = query.shape
    num_kv_heads = cache.num_kv_heads
    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    keys, values = cache.gather(layer_index, slot_table.reshape(-1))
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
    """
    Attends one sequence's prefill chunk against its whole cached context, which lets a
    chunk starting partway through a sequence read the tokens cached before it.

    @param query: Queries of shape (query_length, num_heads, head_dim) for this chunk.
    @param cache: Cache the sequence's keys and values have already been written to.
    @param layer_index: Decoder layer being computed.
    @param slot_indices: Slots covering the sequence's entire context in logical order; the
        final `query_length` entries belong to these queries.
    @param past_length: Tokens cached before this chunk, which is the absolute position of
        its first query.
    @return: Attention output of shape (query_length, num_heads, head_dim), in the query dtype.
    """
    keys, values = cache.gather(layer_index, slot_indices)
    return dense_attention(query, keys, values, causal=True, query_offset=past_length)
