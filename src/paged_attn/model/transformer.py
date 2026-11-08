"""Llama-shaped decoder that reads and writes its KV through a paged cache.

Weights are random: this project measures inference mechanics (memory, latency,
scheduling), not model quality. Shapes follow the public checkpoints in `config.py`,
and projection names match their state dicts, so real weights can be loaded later
without touching this code.

Two call shapes, both over a flat token dimension with no padded batch dimension:
prefill takes one sequence's chunk of tokens and is causal within its context, while
decode takes exactly one token for each of several sequences, each attending to its own
context.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from paged_attn.kernels.paged_attention import paged_decode_attention, paged_prefill_attention
from paged_attn.kv_cache.paged_cache import PagedKVCache
from paged_attn.model.config import ModelConfig


@dataclass
class PrefillInput:
    """
    Attention addressing for one sequence's prefill chunk.

    `slot_indices` has shape (context_length,) and covers the sequence's whole context in
    logical order; the tokens passed to forward are its final entries.
    """

    slot_indices: torch.Tensor
    past_length: int

    @property
    def is_prefill(self) -> bool:
        """
        Marks this as the prefill call shape.

        @return: Always True.
        """
        return True


@dataclass
class DecodeInput:
    """
    Attention addressing for one decode step across a batch of sequences.

    `write_slots` has shape (num_sequences,) and holds the destination slot for this step's
    key and value per sequence; `slot_table` and `valid_mask` have shape
    (num_sequences, max_context_length) and come from `build_slot_table`.
    """

    write_slots: torch.Tensor
    slot_table: torch.Tensor
    valid_mask: torch.Tensor

    @property
    def is_prefill(self) -> bool:
        """
        Marks this as the decode call shape.

        @return: Always False.
        """
        return False


class RMSNorm(nn.Module):
    """Root-mean-square layer norm, accumulated in float32 regardless of activation dtype."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        """
        Creates a unit-initialized scale vector.

        @param hidden_size: Channels to normalize over.
        @param eps: Floor added to the mean square before the reciprocal square root.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Normalizes the last dimension and applies the learned scale.

        @param hidden: Activations of shape (num_tokens, hidden_size).
        @return: Normalized activations of the same shape and dtype as the input.
        """
        input_dtype = hidden.dtype
        hidden = hidden.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.eps)
        return (hidden * self.weight.float()).to(input_dtype)


class RotaryEmbedding(nn.Module):
    """
    Precomputed rotary position tables, indexed by each token's absolute position rather
    than its offset in the batch, which is what lets a decode step rotate correctly for
    sequences at different lengths.
    """

    def __init__(self, head_dim: int, max_positions: int, theta: float) -> None:
        """
        Builds cosine and sine tables of shape (max_positions, head_dim / 2).

        @param head_dim: Channels per head; must be even.
        @param max_positions: Longest absolute position the tables cover.
        @param theta: Rotary base frequency, 10000 for Llama 2 and 500000 for Llama 3.
        """
        super().__init__()
        inverse_frequencies = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inverse_frequencies)
        self.register_buffer("cos_table", angles.cos(), persistent=False)
        self.register_buffer("sin_table", angles.sin(), persistent=False)

    def forward(self, vectors: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Rotates each token's heads by the angle for its absolute position, pairing channel
        `i` with channel `i + head_dim / 2` as the Llama checkpoints expect.

        @param vectors: Queries or keys of shape (num_tokens, num_heads, head_dim).
        @param positions: Absolute position per token, shape (num_tokens,).
        @return: Rotated tensor of the same shape and dtype as `vectors`.
        """
        cos = self.cos_table[positions].unsqueeze(1)
        sin = self.sin_table[positions].unsqueeze(1)
        first_half, second_half = vectors.float().chunk(2, dim=-1)
        rotated = torch.cat(
            (first_half * cos - second_half * sin, second_half * cos + first_half * sin), dim=-1
        )
        return rotated.to(vectors.dtype)


class PagedAttentionLayer(nn.Module):
    """Grouped-query self-attention whose only key/value storage is the paged cache."""

    def __init__(self, config: ModelConfig, layer_index: int, rotary: RotaryEmbedding) -> None:
        """
        Builds the four projections for one attention layer.

        @param config: Model shape; supplies head counts and hidden size.
        @param layer_index: Which layer's slot space in the cache this writes and reads.
        @param rotary: Position tables shared by every layer.
        """
        super().__init__()
        self.layer_index = layer_index
        self.rotary = rotary
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cache: PagedKVCache,
        attention_input: PrefillInput | DecodeInput,
    ) -> torch.Tensor:
        """
        Projects and rotates the step's tokens, publishes their keys and values to the
        cache, then attends through the block table for whichever call shape was given.

        @param hidden: Normalized activations of shape (num_tokens, hidden_size).
        @param positions: Absolute position per token, shape (num_tokens,).
        @param cache: Cache this layer writes its keys and values into.
        @param attention_input: Prefill or decode addressing; for prefill the new tokens are
            assumed to be the final `num_tokens` entries of its slot list.
        @return: Attention output projected back to shape (num_tokens, hidden_size).
        """
        num_tokens = hidden.shape[0]
        query = self.q_proj(hidden).view(num_tokens, self.num_heads, self.head_dim)
        keys = self.k_proj(hidden).view(num_tokens, self.num_kv_heads, self.head_dim)
        values = self.v_proj(hidden).view(num_tokens, self.num_kv_heads, self.head_dim)

        query = self.rotary(query, positions)
        keys = self.rotary(keys, positions)

        if attention_input.is_prefill:
            write_slots = attention_input.slot_indices[-num_tokens:]
            cache.write(self.layer_index, keys, values, write_slots)
            attended = paged_prefill_attention(
                query,
                cache,
                self.layer_index,
                attention_input.slot_indices,
                attention_input.past_length,
            )
        else:
            cache.write(self.layer_index, keys, values, attention_input.write_slots)
            attended = paged_decode_attention(
                query,
                cache,
                self.layer_index,
                attention_input.slot_table,
                attention_input.valid_mask,
            )

        return self.o_proj(attended.reshape(num_tokens, self.num_heads * self.head_dim))


class SwiGLUMLP(nn.Module):
    """Gated feed-forward block with a SiLU gate, as in Llama."""

    def __init__(self, config: ModelConfig) -> None:
        """
        Builds the gate, up, and down projections.

        @param config: Model shape; supplies hidden and intermediate sizes.
        """
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Applies the gated projection.

        @param hidden: Normalized activations of shape (num_tokens, hidden_size).
        @return: Activations of shape (num_tokens, hidden_size).
        """
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class DecoderLayer(nn.Module):
    """One pre-norm decoder layer: paged attention, then a gated feed-forward block."""

    def __init__(self, config: ModelConfig, layer_index: int, rotary: RotaryEmbedding) -> None:
        """
        Builds the layer's two norms, attention, and feed-forward block.

        @param config: Model shape.
        @param layer_index: Which layer's slot space in the cache attention uses.
        @param rotary: Position tables shared by every layer.
        """
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = PagedAttentionLayer(config, layer_index, rotary)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cache: PagedKVCache,
        attention_input: PrefillInput | DecodeInput,
    ) -> torch.Tensor:
        """
        Runs the layer's two residual branches.

        @param hidden: Activations of shape (num_tokens, hidden_size).
        @param positions: Absolute position per token, shape (num_tokens,).
        @param cache: Cache attention writes to and reads from.
        @param attention_input: Prefill or decode addressing.
        @return: Activations of shape (num_tokens, hidden_size).
        """
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), positions, cache, attention_input
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class PagedTransformer(nn.Module):
    """Decoder-only transformer whose only KV storage is the paged cache passed to forward."""

    def __init__(self, config: ModelConfig) -> None:
        """
        Builds embeddings, the decoder stack, the final norm, and the output projection.

        @param config: Model shape, which also fixes the cache geometry `new_cache` returns.
        """
        super().__init__()
        self.config = config
        rotary = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            DecoderLayer(config, index, rotary) for index in range(config.num_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: PagedKVCache,
        attention_input: PrefillInput | DecodeInput,
    ) -> torch.Tensor:
        """
        Runs the decoder stack and returns normalized hidden states, leaving the output
        projection to `compute_logits` so a long prefill need not materialize a
        vocabulary-sized row for every token it just cached.

        @param token_ids: Token identifiers of shape (num_tokens,).
        @param positions: Absolute position per token, shape (num_tokens,).
        @param cache: Cache the layers write their keys and values into.
        @param attention_input: Prefill addressing for one sequence, or decode addressing for
            a batch with one token each, in the same order as `token_ids`.
        @return: Normalized hidden states of shape (num_tokens, hidden_size).
        """
        hidden = self.embed_tokens(token_ids)
        for layer in self.layers:
            hidden = layer(hidden, positions, cache, attention_input)
        return self.norm(hidden)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Projects hidden states to vocabulary logits.

        @param hidden: Normalized hidden states of shape (num_rows, hidden_size), typically
            just the rows whose next token is about to be sampled.
        @return: Logits of shape (num_rows, vocab_size).
        """
        return self.lm_head(hidden)

    def new_cache(
        self,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> PagedKVCache:
        """
        Allocates a paged cache whose head geometry matches this model.

        @param num_blocks: Blocks in the pool; fixes the KV memory budget.
        @param block_size: Tokens per block.
        @param dtype: Element type of the cached keys and values.
        @param device: Device the cache lives on.
        @return: Cache sized for this model's layers, key/value heads, and head dimension.
        """
        return PagedKVCache(
            num_layers=self.config.num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            dtype=dtype,
            device=device,
        )
