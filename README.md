# GPT Language Model — LLM Inference Optimization

A 7.24M-parameter GPT-style Transformer implemented from scratch in PyTorch, focused on autoregressive inference, KV cache optimization, GPU performance profiling, and efficient attention execution.

The project follows a profiling-driven optimization approach: establish baselines, identify bottlenecks, implement optimizations, verify numerical correctness, and benchmark performance.

## Model Architecture

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Model parameters | 7,242,305 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 384 |
| Head dimension | 96 |
| Maximum context length | 256 |
| Vocabulary size | 65 |
| Precision | FP32 |
| Benchmark batch size | 1 |

## Implemented Optimizations

1. **Dynamic KV Cache** — eliminates redundant key and value computations during autoregressive decoding.
2. **Static KV Cache** — replaces repeated cache concatenation with preallocated buffers and in-place updates.
3. **Optimized Attention Masking** — eliminates unnecessary causal masking during single-token decoding.
4. **Vectorized Multi-Head Attention** — replaces independent attention head operations with batched tensor operations.
5. **Fused QKV Projection** — combines query, key, and value projections into one linear operation.
6. **Scaled Dot-Product Attention (SDPA)** — replaces manual attention computation with PyTorch's optimized attention backends.

## Performance Results

### Decode Latency

Benchmarks use synchronized CUDA wall-clock measurements across context lengths of 32, 64, 128, and 255 tokens.

Values represent the mean of median latencies across the four context lengths.

| Optimization | Baseline (ms) | Optimized (ms) | Speedup | Latency Reduction |
|---|---:|---:|---:|---:|
| Dynamic KV Cache | 8.726 | 10.232 | 0.85x | -17.26% |
| Static KV Cache | 10.062 | 10.274 | 0.98x | -2.10% |
| Optimized Masking | 11.697 | 8.747 | 1.34x | 25.22% |
| Vectorized Attention | 5.991 | 2.592 | 2.31x | 56.73% |
| Fused QKV Projection | 3.111 | 2.882 | 1.08x | 7.35% |
| Memory-Efficient SDPA | 2.409 | 2.016 | 1.19x | 16.31% |

Each optimization is compared against its preceding implementation within an independent benchmark. These speedups are not cumulative.

### Operator-Level Improvements

Measured during single-token decoding at a context length of 255 tokens.

| Optimization | Metric | Before | After |
|---|---|---:|---:|
| Dynamic KV Cache | Aggregate GPU operator time | 4.409 ms | 1.457 ms |
| Static KV Cache | Concatenation memory attribution | 3,078 KiB | 6 KiB |
| Static KV Cache | Concatenation calls | 36 | 4 |
| Optimized Masking | Total ATen calls | 1,654 | 1,238 |
| Vectorized Attention | Total ATen calls | 1,238 | 502 |
| Vectorized Attention | Attention matrix multiplication calls | 32 | 8 |
| Fused QKV | QKV projection calls | 12 | 4 |
| Fused QKV | Total ATen calls | 502 | 474 |
| Memory-Efficient SDPA | CUDA kernel executions | 66 | 54 |

### SDPA Backend Comparison

Average measured latency across all four context lengths.

| Backend | Prefill (ms) | Decode (ms) |
|---|---:|---:|
| Manual Attention | 3.617 | 2.409 |
| SDPA Math | 3.565 | 2.602 |
| SDPA Memory-Efficient | 2.562 | 2.016 |

Memory-efficient SDPA achieves:

- **29.18% lower prefill latency**
- **16.31% lower decode latency**
- **39.56% fewer prefill CUDA kernel executions**
- **18.18% fewer decode CUDA kernel executions**

FlashAttention benchmarking is not included in the current results.

### KV Cache Memory

| Metric | Value |
|---|---:|
| KV cache growth per token | 12 KiB |
| KV cache capacity | 3 MiB |
| Static cache-update payload at context 255 | 3,072 KiB → 12 KiB |
| Persistent cache buffers after vectorization | 32 → 8 |
| Persistent KV cache capacity after vectorization | Unchanged |

Static KV caching removes repeated full-cache copying, reducing single-token cache-update complexity from O(T) to O(1) for a fixed model architecture.

## Key Findings

- Dynamic KV caching reduced aggregate GPU operator time by up to 3.03x, but increased synchronized decode latency on the tested GPU.
- Static KV caching eliminated nearly all cache concatenation allocation overhead without immediately improving latency.
- Vectorized attention delivered the largest measured decode latency improvement by reducing operator dispatch and batching computation.
- Memory-efficient SDPA improved wall-clock decode latency despite increasing aggregate self GPU time in the profiler.
- Reducing computational complexity alone does not guarantee faster inference; operator dispatch, memory movement, and kernel execution must also be considered.

## Profiling and Validation

- Separate prefill and decode profiling using PyTorch Profiler.
- CPU and CUDA operator activity, ATen calls, and CUDA kernel executions.
- Peak GPU memory, temporary allocations, and persistent KV cache memory.
- Numerical correctness checks for prefill, single-token decoding, and multi-token decoding.
- All recorded correctness tests passed within FP32 numerical tolerance.
- Optimizations preserve the original model parameter count.

## Repository Structure

| Implementation | Benchmark Results |
|---|---|
| [Baseline GPT](v2.py) | — |
| [Dynamic KV Cache](v2_withCache.py) | [Prefill](prefill/) · [Decode](decoding/) |
| [Static KV Cache](v3_withStaticKVCache.py) | [Results](Static_KV_Cache/results/) |
| [Optimized Masking](v4_withOptimizedMask.py) | [Results](Optimized_mask/results/) |
| [Vectorized Attention](v5_vectorizeQKV.py) | [Results](Vectorized_Attention/results/) |
| [Fused QKV Projection](v6_withFusedQKV.py) | [Results](Fused_QKV/results/) |
| [SDPA](v7_SDPAttention.py) | [Results](SDPA_Fused_Attention/results/) |

Each optimization directory contains experimental scripts, correctness tests, latency benchmarks, operator profiles, and optimization summaries.

## Technologies

Python · PyTorch · CUDA · PyTorch Profiler · Pandas · NVIDIA GPUs
