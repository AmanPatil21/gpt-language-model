## Static KV Cache Optimization

### 1. Implementation

The initial dynamic KV cache implementation repeatedly allocates new tensors and copies existing keys and values using `torch.cat()` during autoregressive decoding.

The static KV cache eliminates repeated cache allocations by preallocating fixed-capacity buffers and updating only the newly generated token positions.

```python
self.k_cache[:, start:end, :] = k.detach()
self.v_cache[:, start:end, :] = v.detach()

self.cache_position = end

k = self.k_cache[:, :self.cache_position, :]
v = self.v_cache[:, :self.cache_position, :]
```

| Property | Dynamic KV Cache | Static KV Cache |
|---|---|---|
| Memory allocation | Incremental | Preallocated |
| Single-token cache update complexity | O(T) | O(1) |
| Cache storage addresses | Changing | Stable |
| Historical KV copying | Required | Eliminated |
| Persistent cache capacity | Context dependent | 3 MiB |
| Attention computational complexity | O(T) | O(T) |

### 2. Numerical Correctness Verification

Static KV caching was validated against uncached inference and dynamic KV caching using identical model weights and input tokens.

| Context Length | Uncached vs Dynamic | Uncached vs Static | Dynamic vs Static |
|---:|---:|---:|---:|
| 32 | 1.788e-07 | 1.788e-07 | 0.0 |
| 64 | 2.980e-07 | 2.980e-07 | 0.0 |
| 128 | 2.384e-07 | 2.384e-07 | 0.0 |
| 255 | 4.172e-07 | 4.172e-07 | 0.0 |

All tested configurations passed numerical correctness verification with `rtol=1e-4` and `atol=1e-5`.

Dynamic and static KV cache implementations produced identical final-token logits across all tested context lengths.

Cache storage stability was also verified using `Tensor.data_ptr()` across five consecutive decoding steps for the first attention head.

### 3. Synchronized GPU Decode Latency

All three inference modes were benchmarked in the same experimental environment using CUDA synchronization, five warm-up iterations, and twenty measured iterations.

Cache initialization, prefill and token sampling were excluded from the timed region.

| Context Length | Uncached (ms) | Dynamic KV (ms) | Static KV (ms) | Static vs Dynamic Speedup |
|---:|---:|---:|---:|---:|
| 32 | 6.380 | 7.825 | 7.950 | 0.984x |
| 64 | 6.346 | 7.748 | 7.866 | 0.985x |
| 128 | 7.426 | 7.947 | 8.025 | 0.990x |
| 255 | 6.522 | 7.827 | 7.918 | 0.988x |

Static KV caching did not demonstrate a wall-clock latency improvement in the current eager PyTorch implementation. Measured latency increased by approximately 0.98–1.59% relative to dynamic caching.

Additional independent benchmark repetitions are required to determine whether these small differences are statistically meaningful.

### 4. Operator-Level Profiling

Dynamic and static cache implementations were profiled at context length 255.

| Operator | Dynamic Calls | Static Calls | Dynamic Self CPU (ms) | Static Self CPU (ms) | Dynamic Self GPU (ms) | Static Self GPU (ms) |
|---|---:|---:|---:|---:|---:|---:|
| aten::cat | 36 | 4 | 0.631 | 0.078 | 0.167 | 0.017 |
| aten::copy_ | 16 | 48 | 0.185 | 0.496 | 0.044 | 0.130 |
| aten::slice | 0 | 32 | 0.000 | 0.207 | 0.000 | 0.000 |
| aten::as_strided | 221 | 253 | 0.225 | 0.338 | 0.000 | 0.000 |
| aten::arange | 66 | 66 | 0.490 | 0.495 | 0.082 | 0.082 |
| aten::mm | 48 | 48 | 1.193 | 1.207 | 0.366 | 0.365 |
| aten::addmm | 13 | 13 | 0.445 | 0.475 | 0.181 | 0.186 |
| aten::bmm | 32 | 32 | 0.991 | 1.124 | 0.168 | 0.179 |

Static caching eliminates all 32 KV-specific concatenation operations. The four remaining concatenation operations correspond to combining attention head outputs across the four Transformer layers.

The additional `copy_`, `slice`, and `as_strided` events reflect the introduction of in-place cache updates and tensor view operations.

### 5. Memory Allocation Analysis

| Metric | Dynamic KV | Static KV | Reduction |
|---|---:|---:|---:|
| Concatenation calls | 36 | 4 | 88.9% |
| Memory allocation attributed to concatenation | 3078 KiB | 6 KiB | 99.8% |
| Theoretical cache-update payload writes | 3072 KiB | 12 KiB | 99.6% |
| Concatenation Self CPU time | 0.631 ms | 0.078 ms | 87.6% |
| Concatenation Self GPU time | 0.167 ms | 0.017 ms | 89.8% |

At context length 255, static caching reduces theoretical cache-update payload writes by **256x** by eliminating repeated copying of historical KV entries.

These figures represent operator-attributed memory allocation and theoretical payload writes, rather than measured HBM traffic or total peak GPU memory consumption.

Static caching introduces a space-time trade-off by allocating the maximum cache capacity upfront.

### 6. Cache-Related Operator Activity

The combined self execution times of `aten::cat`, `aten::copy_`, `aten::slice`, and `aten::as_strided` were compared to evaluate changes in selected cache-related operators.

| Metric | Dynamic KV | Static KV | Change |
|---|---:|---:|---:|
| Combined Self CPU time | 1.041 ms | 1.119 ms | +7.49% |
| Combined Self GPU time | 0.211 ms | 0.147 ms | -30.3% |
| Synchronized decode latency | 7.827 ms | 7.918 ms | +1.17% |

These selected operators also perform non-cache-related work elsewhere in the model. Their aggregate execution times therefore do not represent exclusively KV cache management overhead.

### 7. Key Findings

- Eliminated repeated KV cache storage allocations during decoding.
- Reduced single-token cache-update complexity from O(T) to O(1).
- Reduced memory allocation attributed to concatenation by 99.8%.
- Reduced theoretical cache-update payload writes by 256x at maximum context.
- Reduced combined self GPU activity of selected cache-related operators by 30.3%.
- Preserved numerical correctness across all tested context lengths.
- Verified stable cache storage addresses across consecutive decoding steps for the tested attention head.
- Identified additional tensor indexing, copying and CPU-side operator overhead as potential remaining bottlenecks.

The optimization improves cache management efficiency but does not yet demonstrate improved wall-clock decode latency.

These findings highlight that algorithmic and memory-management improvements do not necessarily translate into lower inference latency when operator dispatch overhead remains significant.

### Experimental Results

- [Numerical correctness](static_kv_cache/results/correctness.csv)
- [Cache stability verification](static_kv_cache/results/cache_stability.csv)
- [Decode latency benchmark](static_kv_cache/results/latency_benchmark.csv)
- [Complete operator profile](static_kv_cache/results/operator_profile_255.csv)
- [Operator comparison](static_kv_cache/results/operator_comparison_255.csv)
- [Aggregate profiling summary](static_kv_cache/results/profiling_summary_255.csv)
- [Optimization summary](static_kv_cache/results/optimization_summary.csv)
