# Experiments


## Measurements
The methodology for measuring the number of token states, reserved space, internal and external fragmentation are not described in the paper. So, there is not much to build off, but these are the primary measurements made in the experiments.
- A slot holds one token's entire key/value state: all layers, all KV heads, the full head dimension, keys and values. One token in the cache occupies exactly one slot. Its size in bytes is num_layers × num_kv_heads × head_dim × element_size × 2.
- A block is block_size consecutive slots. It is the unit the allocator hands out; nothing is ever allocated in smaller pieces.
- $N$ the number of blocks.
- $B$ the number of tokens per block.
- $m$ the number of blocks the next request needs.
- $r$ is the index for a request in the batch.
- $t_i$ the number of token states within the KV cache. Measured directly from within the block table.
- $H_i$ the number of slots given by the allocator.
- $L_i$ the length of the prompt and the max number of tokens to generate.
- $k_i$ is the number of blocks the engine will make for a request.

The last three numbers always obey the following inequality $t_i \leq L_i \leq H_i$. With these definitions, we can now define the primary measured values as the following.

- $TS$ is the number of tokens in the KV cache from both the prompt and the model. $\sum_r t_r$
- $Res$ is the number of slots reserved and eventually will be used. $\sum_r (\min(L_r, H_r) - t_r)$
- $IF$ is internal fragmentation, and is measured as the number of bytes held past the maximum length. $\sum_r (H_r - \min(L_r, H_r))$
- $EF$ is the number of free units too small to satisfy a request. $\sum_{f} I(k_i < m_i) * k_i * B$ where $f$ is an index over the number of free blocks. Clearly, this is a function of $k_i$ and needs to be aggregated over requests in some way.
- $Free$ is the amount of free space in the KV cache. (N - used_blocks) * B - EF

These five terms satisfy

$$

\frac{TS + Res + IF + EF + Free}{N \cdot B} = 1.

$$

