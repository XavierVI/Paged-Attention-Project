"""Llama-shaped decoder that reads and writes its KV through a paged cache.

Weights are random: this project measures inference mechanics (memory, latency,
scheduling), not model quality. Shapes follow the public checkpoints in `config.py`
so real weights can be loaded later without touching this code.

Two call shapes, both flat (no padded batch dimension):
  * prefill -- one sequence's chunk of tokens, causal within its context
  * decode  -- exactly one token for each of N sequences, each attending to its own context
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
    """Attention addressing for one sequence's prefill chunk."""

    slot_indices: torch.Tensor  # [context_length] every token of the sequence, logical order
    past_length: int  # tokens already in the cache before this chunk

    @property
    def is_prefill(self) -> bool:
        return True


@dataclass
class DecodeInput:
    """Attention addressing for one decode step across a batch of sequences."""

    write_slots: torch.Tensor  # [num_sequences] where this step's K/V go
    slot_table: torch.Tensor  # [num_sequences, max_context_length]
    valid_mask: torch.Tensor  # [num_sequences, max_context_length]

    @property
    def is_prefill(self) -> bool:
        return False


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden.dtype
        hidden = hidden.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.eps)
        return (hidden * self.weight.float()).to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE tables, indexed by each token's absolute position."""

    def __init__(self, head_dim: int, max_positions: int, theta: float) -> None:
        super().__init__()
        inverse_frequencies = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inverse_frequencies)
        self.register_buffer("cos_table", angles.cos(), persistent=False)
        self.register_buffer("sin_table", angles.sin(), persistent=False)

    def forward(self, vectors: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate [num_tokens, num_heads, head_dim] in place of its two halves."""
        cos = self.cos_table[positions].unsqueeze(1)  # [num_tokens, 1, head_dim/2]
        sin = self.sin_table[positions].unsqueeze(1)
        first_half, second_half = vectors.float().chunk(2, dim=-1)
        rotated = torch.cat(
            (first_half * cos - second_half * sin, second_half * cos + first_half * sin), dim=-1
        )
        return rotated.to(vectors.dtype)


class PagedAttentionLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int, rotary: RotaryEmbedding) -> None:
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
        """Project, rotate, publish this step's K/V to the cache, then attend through it."""
        num_tokens = hidden.shape[0]
        query = self.q_proj(hidden).view(num_tokens, self.num_heads, self.head_dim)
        keys = self.k_proj(hidden).view(num_tokens, self.num_kv_heads, self.head_dim)
        values = self.v_proj(hidden).view(num_tokens, self.num_kv_heads, self.head_dim)

        query = self.rotary(query, positions)
        keys = self.rotary(keys, positions)

        if attention_input.is_prefill:
            # The new tokens are the tail of the sequence's slot list.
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
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int, rotary: RotaryEmbedding) -> None:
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
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), positions, cache, attention_input
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class PagedTransformer(nn.Module):
    """Decoder-only transformer whose only KV storage is the paged cache passed to forward."""

    def __init__(self, config: ModelConfig) -> None:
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
        """Run the stack and return normalized hidden states [num_tokens, hidden_size].

        Logits are left to `compute_logits` so a prefill of thousands of tokens does not
        have to materialize a vocab-sized row for every token it just cached.
        """
        hidden = self.embed_tokens(token_ids)
        for layer in self.layers:
            hidden = layer(hidden, positions, cache, attention_input)
        return self.norm(hidden)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)

    def new_cache(
        self,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> PagedKVCache:
        return PagedKVCache(
            num_layers=self.config.num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            dtype=dtype,
            device=device,
        )
