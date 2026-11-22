# Experiments


## KV Cache Structure
The KV cache stores key-value vectors produced by the layers in a transformer for a single token. The size of a single KV cache entry, in bytes, is

```
KV bytes per token = 2 × L × G × d × b
```

where
- 2 = one key and one value
- L = number of layers
- G = number of KV heads
- d = head dimension
- b = bytes per number (i.e., 2 for FP16/BF16)

A **block** is a collection of contiguous KV cache entries. Clearly, the state of the KV cache changes over time. Let `KV(t) = { IF(t), EF(t), Res(t), TS(t), Free(t) }` denote the state of the KV cache at time step `t`. The goal is to measure the quantities at each time step and store them in a database.


## Measurements
The methodology for measuring the number of token states, reserved space, internal and external fragmentation are not described in the paper. So, there is not much to build off, but these are the primary measurements made in the experiments.

#### Definitions
- $C$: the number of bytes within a KV cache entry.
- $N$: the number of KV cache entries.
- $B$: the size of a block (in terms of entries, not bytes).
- $IF$: internal fragmentation (bytes which will never be used, request state = Finished).
- $EF$: external fragmentation.
- $TS$: bytes used for token states.
- $Res$: bytes reserved for token states (bytes which may eventually be used, request state = running / waiting).
- $Free$: bytes not used but are large enough to satisfy a request.

For simplicity, let internal fragmentation is defined as the amount of allocated space past the prompt size and the maximum number of tokens to generate. This should be directly measurable and means IF is not state dependent for an allocation.

External fragmentation is the amount of space which is too small to fullfil the request(s) being processed in the current time step. This is aggregated using the smallest pending request. For the contiguous allocators, this is simply a sum of all available blocks which are strictly less than the amount of space requested. The fixed-sized allocators will simply always keep this at zero.

Free space is computed as the following

$$

Free = CN - [IF + Res + TS] = CN - Used space

$$

The token states should be directly measurable by incrementing a counter each time the model stores its token state for a running request.


