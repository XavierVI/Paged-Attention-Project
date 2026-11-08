from paged_attn.model.config import TINYLLAMA_1B


def test_tinyllama_kv_bytes_per_token():
    """Per-token KV cost follows from layers, key/value heads, head dimension, and dtype."""
    # 2 (K,V) * 22 layers * 4 kv heads * 64 head_dim * 2 bytes (fp16)
    assert TINYLLAMA_1B.head_dim == 64
    assert TINYLLAMA_1B.kv_bytes_per_token() == 2 * 22 * 4 * 64 * 2
