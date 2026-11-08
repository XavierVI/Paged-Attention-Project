from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """
    Shape of one Llama-style decoder, matching the public checkpoints so real weights can
    be loaded against it.

    `max_position_embeddings` bounds the rotary tables, and `num_kv_heads` below
    `num_attention_heads` means grouped-query attention.
    """

    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    intermediate_size: int
    max_position_embeddings: int = 4096
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        """
        Channels per attention head.

        @return: Hidden size divided by the number of attention heads.
        """
        return self.hidden_size // self.num_attention_heads

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Bytes of KV cache one token occupies across all layers (K and V)."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes


# Llama-shaped configs small enough to leave real KV-cache headroom on a 16 GB card.
# Shapes match the public checkpoints so we can optionally load real weights for correctness checks.
TINYLLAMA_1B = ModelConfig(
    vocab_size=32000, hidden_size=2048, num_layers=22,
    num_attention_heads=32, num_kv_heads=4, intermediate_size=5632,
    max_position_embeddings=2048,
)
LLAMA32_1B = ModelConfig(
    vocab_size=128256, hidden_size=2048, num_layers=16,
    num_attention_heads=32, num_kv_heads=8, intermediate_size=8192,
    max_position_embeddings=131072, rope_theta=500000.0,
)
