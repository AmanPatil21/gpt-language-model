# Vectorized Multi-Head Attention

## Overview

This optimization restructures the GPT attention implementation to execute all attention heads through batched tensor operations rather than independently dispatching operations for each head.

The objective is to reduce CPU dispatch overhead, repeated GPU operations, tensor metadata operations, and KV cache management overhead while preserving the original model architecture and numerical behavior.

## Performance Highlights

| Metric | Result |
|---|---:|
| Average synchronized GPU decode latency reduction | **56.83%** |
| Maximum decode speedup | **2.330x** |
| Average decode speedup | 2.317x |
| Aggregate Self CPU time reduction | 58.76% |
| Aggregate Self GPU time reduction | 51.28% |
| Total ATen event reduction | 59.45% |
| ATen events eliminated per decode step | 736 |
| QKV projection call reduction | 75% |
| Attention matrix multiplication call reduction | 75% |
| Persistent KV cache buffer reduction | 75% |
| Attention head concatenation elimination | 100% |
| Maximum observed numerical error | 5.96e-07 |
| Model parameter increase | 0% |
| KV cache storage capacity increase | 0% |

## 1. Motivation

The previous implementation executes individual attention heads independently using a Python loop and concatenates their outputs.

```python
out = torch.cat([h(x) for h in self.head], dim=-1)
```

Each attention head independently performs:

- Query, key, and value projections.
- Static KV cache updates.
- Attention score computation.
- Softmax normalization.
- Attention output computation.
- Tensor indexing and metadata operations.

Although these operations are mathematically necessary, executing them separately for every attention head introduces repeated operator dispatches and numerous small GPU operations.

For the current four-layer, four-head architecture, single-token decoding requires 48 independent QKV projections and 32 attention matrix multiplication operations.

Vectorized attention combines these operations across all heads without reducing model capacity or changing the underlying attention mathematics.

## 2. Model Configuration

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only GPT Transformer |
| Trainable parameters | 7,242,305 |
| Transformer layers | 4 |
| Attention heads per layer | 4 |
| Embedding dimension | 384 |
| Attention head dimension | 96 |
| Maximum context length | 256 |
| Vocabulary size | 65 |
| Precision | FP32 |
| Inference batch size | 1 |

### Implementation Versions

| Model | Implementation |
|---|---|
| Baseline | `v4_withOptimizedMask.py` |
| Vectorized | `v5_withVectorizedAttention.py` |

Both implementations retain static KV caching and redundant single-token causal mask elimination.

## 3. Implementation

### 3.1 Vectorized QKV Projections

Previously, every attention head maintained independent projection matrices.

```python
self.query = nn.Linear(n_embd, head_size, bias=False)
self.key = nn.Linear(n_embd, head_size, bias=False)
self.value = nn.Linear(n_embd, head_size, bias=False)
```

Each projection produced an output with shape:

```text
(B, T, D)
```

The vectorized implementation replaces the individual projection matrices with three larger projection matrices covering all attention heads.

```python
self.query = nn.Linear(n_embd, n_embd, bias=False)
self.key = nn.Linear(n_embd, n_embd, bias=False)
self.value = nn.Linear(n_embd, n_embd, bias=False)
```

The projected tensors are reshaped and transposed to expose the attention head dimension.

```python
q = self.query(x).view(
    B, T, self.num_heads, self.head_size
).transpose(1, 2)

k = self.key(x).view(
    B, T, self.num_heads, self.head_size
).transpose(1, 2)

v = self.value(x).view(
    B, T, self.num_heads, self.head_size
).transpose(1, 2)
```

Tensor transformation:

```text
(B, T, C)
    |
    | Linear projection
    v
(B, T, C)
    |
    | Reshape
    v
(B, T, H, D)
    |
    | Transpose
    v
(B, H, T, D)
```

Where:

- `B`: Batch size
- `T`: Number of input tokens
- `C`: Embedding dimension
- `H`: Number of attention heads
- `D`: Attention head dimension
- `S`: Total valid cached sequence length

This reduces QKV projection operations from 12 to 3 per Transformer layer.

Q, K, and V remain separate projections. Combining them into a single projection is reserved for the subsequent fused QKV optimization.

### 3.2 Vectorized Static KV Cache

The previous implementation maintained independent key and value cache buffers for every attention head.

```python
self.k_cache = torch.empty(
    (B, self.cache_capacity, D)
)

self.v_cache = torch.empty(
    (B, self.cache_capacity, D)
)
```

The vectorized implementation maintains two cache buffers per Transformer layer, incorporating all attention heads.

```python
self.k_cache = torch.empty(
    (B, H, self.cache_capacity, D),
    device=k.device,
    dtype=k.dtype
)

self.v_cache = torch.empty(
    (B, H, self.cache_capacity, D),
    device=v.device,
    dtype=v.dtype
)
```

Cache updates are performed simultaneously across all heads.

```python
start = self.cache_position
end = start + T

if end > self.cache_capacity:
    raise ValueError("Cache capacity exceeded")

self.k_cache[:, :, start:end, :] = k.detach()
self.v_cache[:, :, start:end, :] = v.detach()

self.cache_position = end

k = self.k_cache[:, :, :end, :]
v = self.v_cache[:, :, :end, :]
```

### Cache Organization Comparison

| Metric | Baseline | Vectorized |
|---|---:|---:|
| Cache tensor shape | (1, 256, 96) | (1, 4, 256, 96) |
| KV buffers per layer | 8 | 2 |
| Total KV buffers | 32 | 8 |
| Size per buffer | 96 KiB | 384 KiB |
| Total KV cache capacity | 3 MiB | 3 MiB |
| KV payload written per token | 12 KiB | 12 KiB |
| Cache position variables | 16 | 4 |
| Cache copy operations per decode | 32 | 8 |

The number of persistent cache buffers decreases by 75%, while total theoretical KV cache storage remains unchanged.

Every attention head retains its own distinct key and value data. Vectorization consolidates storage rather than sharing key and value representations between heads.

Static KV caching reduces the amount of historical data copied during cache updates. Vectorized KV caching reduces the number of operations required to perform those updates.

### 3.3 Batched Attention Computation

Attention scores are computed simultaneously for all attention heads.

```python
wei = q @ k.transpose(-2, -1) * self.head_size ** -0.5
```

Tensor dimensions:

```text
Q:          (B, H, T, D)
K:          (B, H, S, D)
K^T:        (B, H, D, S)

Q @ K^T:    (B, H, T, S)
```

Softmax normalization and attention output computation are also vectorized.

```python
wei = F.softmax(wei, dim=-1)
wei = self.atten_dropout(wei)

out = wei @ v
```

Output dimensions:

```text
(B, H, T, S) @ (B, H, S, D)

                  |

                  v

             (B, H, T, D)
```

This reduces attention matrix multiplication operations from eight to two per Transformer layer.

### 3.4 Shared Causal Mask

The causal mask is generated once per Transformer layer and broadcast across all attention heads.

```python
if self.use_cache:

    if T > 1:

        past_len = self.cache_position - T

        q_pos = torch.arange(
            past_len,
            past_len + T,
            device=x.device
        )

        k_pos = torch.arange(
            k.shape[-2],
            device=x.device
        )

        mask = k_pos[None, :] <= q_pos[:, None]

        wei = wei.masked_fill(
            ~mask,
            float("-inf")
        )

else:

    wei = wei.masked_fill(
        self.tril[:T, :T] == 0,
        float("-inf")
    )
```

The attention scores have shape `(B, H, T, S)`, while the mask has shape `(T, S)`.

PyTorch broadcasting applies the same causal mask to all attention heads.

The previous redundant mask elimination optimization is preserved for single-token cached decoding.

### 3.5 Elimination of Attention Head Concatenation

The previous implementation combines independently computed attention head outputs through concatenation.

```python
out = torch.cat([h(x) for h in self.head], dim=-1)
```

The vectorized implementation combines the head dimension through tensor transposition and reshaping.

```python
out = out.transpose(1, 2).contiguous().view(B, T, C)

out = self.proj(out)
out = self.dropout(out)
```

Tensor transformation:

```text
(B, H, T, D)
    |
    | Transpose
    v
(B, T, H, D)
    |
    | Contiguous + reshape
    v
(B, T, C)
```

This removes explicit attention head concatenation. Depending on the tensor layout, making the output contiguous may still require a memory copy.

## 4. Weight Transfer

The baseline and vectorized models have different projection weight layouts.

Baseline query weights per layer:

```text
Head 0: (96, 384)
Head 1: (96, 384)
Head 2: (96, 384)
Head 3: (96, 384)
```

Vectorized query weights:

```text
(384, 384)
```

Equivalent model weights are constructed by concatenating the original projection matrices along the output-feature dimension.

```python
for i, block in enumerate(source_model.blocks):

    heads = block.sa.head

    for projection in ["query", "key", "value"]:

        weights = [
            getattr(head, projection).weight.detach()
            for head in heads
        ]

        target_list[
            f"blocks.{i}.sa.{projection}.weight"
        ] = torch.cat(weights, dim=0)

    target_list[f"blocks.{i}.sa.tril"] = heads[0].tril
```

All unchanged model parameters and compatible buffers are copied directly.

Weight concatenation is performed once during model initialization, not during inference.

Both models retain the same trainable parameter count of 7,242,305.

## 5. Numerical Correctness

Numerical correctness was evaluated using equivalent model weights and identical input tokens.

The verification tolerance was:

```python
torch.testing.assert_close(
    baseline_logits,
    vectorized_logits,
    rtol=1e-4,
    atol=1e-5
)
```

### 5.1 Prefill and Single-Token Decode

| Context Length | Prefill Max Error | Decode Max Error | Status |
|---:|---:|---:|---|
| 32 | 3.576279e-07 | 2.384186e-07 | PASSED |
| 64 | 4.768372e-07 | 2.980232e-07 | PASSED |
| 128 | 4.768372e-07 | 2.384186e-07 | PASSED |
| 255 | 5.960464e-07 | 1.788139e-07 | PASSED |

### 5.2 Multi-Token Decode

| Cached Context | New Tokens | Maximum Error | Status |
|---:|---:|---:|---|
| 32 | 1 | 2.980232e-07 | PASSED |
| 32 | 2 | 2.384186e-07 | PASSED |
| 32 | 4 | 4.768372e-07 | PASSED |
| 32 | 8 | 4.768372e-07 | PASSED |

All eight tested configurations passed numerical correctness verification.

The maximum observed logit error was **5.960464e-07**.

These small differences are consistent with FP32 rounding and differences in matrix multiplication execution.

The results demonstrate numerical equivalence within the specified tolerance across the tested workloads, rather than bitwise identical outputs.

## 6. Synchronized GPU Decode Latency

### Experimental Methodology

- Equivalent model weights.
- Identical input tokens for both implementations.
- Five warm-up iterations.
- Twenty measured iterations.
- Median synchronized CUDA wall-clock latency.
- Alternating model execution order.
- Prefill and cache initialization excluded from the timed region.
- Gradient computation disabled.
- Both models executed in evaluation mode.

### Results

| Context Length | Baseline (ms) | Vectorized (ms) | Speedup | Latency Reduction |
|---:|---:|---:|---:|---:|
| 32 | 7.520801 | 3.239777 | 2.321394x | 56.92% |
| 64 | 7.399544 | 3.175699 | 2.330052x | 57.08% |
| 128 | 7.441066 | 3.251274 | 2.288661x | 56.31% |
| 255 | 7.386861 | 3.175120 | 2.326483x | 57.02% |
| **Average** | **7.437068** | **3.210468** | **2.316648x** | **56.83%** |

Vectorized attention achieves:

- **56.83% average synchronized GPU decode latency reduction.**
- **Up to 2.330x single-token decode speedup.**
- Approximately 4.23 ms saved per decoding step.
- Consistent latency reductions across all tested context lengths.

The average speedup and average percentage reduction are calculated as arithmetic means of the context-specific results.

The measured improvement is relative to the redundant mask elimination baseline, not the original uncached model.

## 7. Aggregate Operator Profiling

Both implementations were profiled during single-token decoding at context length 255 using PyTorch Profiler.

| Metric | Baseline | Vectorized | Reduction |
|---|---:|---:|---:|
| Aggregate Self CPU time | 7.495 ms | 3.091 ms | 58.76% |
| Aggregate Self GPU time | 1.098 ms | 0.535 ms | 51.28% |
| Recorded ATen events | 1238 | 502 | 59.45% |
| Synchronized decode latency | 7.387 ms | 3.175 ms | 57.02% |

The vectorized implementation eliminates 736 recorded ATen events per decoding step.

The simultaneous reductions in CPU activity, GPU activity, recorded operator counts, and wall-clock latency support the effectiveness of batching attention head operations.

Aggregate profiler activity measurements are distinct from synchronized wall-clock measurements.

## 8. Operator-Level Analysis

### 8.1 Theoretical vs. Measured Operator Counts

| Operator | Baseline | Expected | Measured | Reduction |
|---|---:|---:|---:|---:|
| aten::mm | 48 | 12 | 12 | 75% |
| aten::bmm | 32 | 8 | 8 | 75% |
| aten::_softmax | 16 | 4 | 4 | 75% |
| aten::copy_ | 32 | 8 | 8 | 75% |
| aten::slice | 32 | 8 | 8 | 75% |
| aten::cat | 4 | 0 | 0 | 100% |
| aten::arange | 2 | 2 | 2 | 0% |

All listed theoretical operator count predictions match the measured profiler results.

These counts represent recorded ATen events, not individual CUDA kernel launches.

### 8.2 CPU Operator Activity

| Operator | Baseline Self CPU (ms) | Vectorized Self CPU (ms) |
|---|---:|---:|
| aten::mm | 1.047 | 0.284 |
| aten::bmm | 0.970 | 0.227 |
| aten::_softmax | 0.183 | 0.045 |
| aten::copy_ | 0.290 | 0.096 |
| aten::cat | 0.070 | 0.000 |
| aten::slice | 0.176 | 0.038 |
| aten::as_strided | 0.214 | 0.090 |
| aten::arange | 0.018 | 0.021 |

The reduction in CPU-side activity is consistent with fewer independent attention operations, cache updates, and tensor metadata operations.

### 8.3 GPU Operator Activity

| Operator | Baseline Self GPU (ms) | Vectorized Self GPU (ms) | Reduction |
|---|---:|---:|---:|
| aten::mm | 0.364952 | 0.099391 | 72.77% |
| aten::bmm | 0.178077 | 0.059584 | 66.54% |
| aten::_softmax | 0.082874 | 0.021375 | 74.21% |
| aten::copy_ | 0.085630 | 0.033120 | 61.32% |
| aten::cat | 0.017472 | 0.000000 | 100% |
| aten::addmm | 0.186712 | 0.179326 | 3.96% |

Key observations:

- QKV projection GPU activity decreased substantially.
- Batched attention matrix multiplication reduced aggregate GPU execution time.
- Softmax execution was consolidated across attention heads.
- Static KV cache copy activity decreased.
- Attention head concatenation was eliminated.

### 8.4 Unchanged Linear Projections

The `aten::addmm` operator count remains unchanged at 13.

These operations correspond to:

- Four attention output projections.
- Eight feed-forward network projections.
- One language model output projection.

| Metric | Baseline | Vectorized |
|---|---:|---:|
| aten::addmm calls | 13 | 13 |
| Self CPU time | 0.405276 ms | 0.389132 ms |
| Self GPU time | 0.186712 ms | 0.179326 ms |
| Self GPU memory attribution | 36.5 KiB | 36.5 KiB |

The unchanged operation count and broadly similar execution times provide a useful comparison against the substantial reductions in vectorized attention operations.

## 9. Tensor Metadata and Dispatch Overhead

Vectorization introduces explicit head reshaping and transposition. However, these operations are performed collectively rather than repeatedly for each attention head.

| Operator | Baseline Calls | Vectorized Calls | Reduction |
|---|---:|---:|---:|
| aten::reshape | 113 | 29 | 74.34% |
| aten::view | 142 | 86 | 39.44% |
| aten::linear | 61 | 25 | 59.02% |
| aten::transpose | 77 | 45 | 41.56% |
| aten::as_strided | 173 | 69 | 60.12% |
| aten::matmul | 80 | 20 | 75.00% |
| **Combined** | **646** | **274** | **57.59%** |

Although vectorization explicitly introduces tensor shape transformations, the total number of selected metadata and dispatch events decreases substantially.

This demonstrates that batching operations can reduce both computational dispatch overhead and the supporting tensor manipulation overhead.

## 10. Memory Allocation Analysis

### 10.1 Selected Operator Memory Attribution

| Operator | Baseline Self GPU Memory (KiB) | Vectorized Self GPU Memory (KiB) |
|---|---:|---:|
| aten::mm | 24.0 | 18.0 |
| aten::bmm | 24.0 | 22.0 |
| aten::_softmax | 16.0 | 16.0 |
| aten::cat | 6.0 | 0.0 |
| aten::addmm | 36.5 | 36.5 |
| **Combined** | **106.5** | **92.5** |

The selected operators exhibit a 14 KiB reduction in combined self GPU memory attribution, corresponding to a 13.15% reduction.

These measurements represent operator-attributed self memory statistics and do not directly establish total GPU peak memory reduction or HBM traffic.

### 10.2 Persistent KV Cache Storage

Baseline:

```text
32 buffers × 96 KiB = 3072 KiB
```

Vectorized:

```text
8 buffers × 384 KiB = 3072 KiB
```

Both implementations maintain a theoretical persistent KV cache capacity of 3 MiB at batch size 1 and maximum context length 256.

The improvement comes from consolidating cache buffers and cache operations rather than reducing the amount of stored KV data.

## 11. Optimization Summary

| Metric | Baseline | Vectorized | Reduction |
|---|---:|---:|---:|
| Decode latency (context 255) | 7.387 ms | 3.175 ms | 57.02% |
| Average decode latency | 7.437 ms | 3.210 ms | 56.83% |
| Aggregate Self CPU time | 7.495 ms | 3.091 ms | 58.76% |
| Aggregate Self GPU time | 1.098 ms | 0.535 ms | 51.28% |
| Total ATen events | 1238 | 502 | 59.45% |
| QKV projection calls | 48 | 12 | 75% |
| Attention matrix multiplication calls | 32 | 8 | 75% |
| Softmax calls | 16 | 4 | 75% |
| KV cache copy calls | 32 | 8 | 75% |
| Head concatenation calls | 4 | 0 | 100% |
| Metadata and dispatch events | 646 | 274 | 57.59% |
| Persistent KV cache buffers | 32 | 8 | 75% |
| Selected operator memory attribution | 106.5 KiB | 92.5 KiB | 13.15% |
| Persistent KV cache capacity | 3072 KiB | 3072 KiB | 0% |
| Trainable model parameters | 7,242,305 | 7,242,305 | 0% |

## 12. Comparison with Previous Optimizations

| Optimization | Primary Objective | Key Result |
|---|---|---|
| Dynamic KV Cache | Avoid redundant historical K/V computation | Up to 66.9% reduction in GPU operator activity |
| Static KV Cache | Avoid repeated cache allocations and historical KV copying | 99.8% reduction in concatenation memory attribution |
| Redundant Decode Mask Elimination | Remove unnecessary causal mask operations | 24.55% average decode latency reduction |
| Vectorized Multi-Head Attention | Batch attention operations across heads | 56.83% average decode latency reduction |

Each optimization is evaluated relative to its corresponding experimental baseline.

Speedups measured in different experimental sessions are not multiplied to establish cumulative performance improvements. A controlled cumulative benchmark will be performed after completing the remaining model-level optimizations.

## 13. Key Findings

- Independent attention head execution introduces substantial operator dispatch overhead in the eager PyTorch implementation.
- Vectorizing attention heads reduces QKV projection and attention matrix multiplication calls by 75%.
- Consolidating static KV caches reduces persistent buffer count and cache copy operations by 75%.
- Explicit attention head concatenation is eliminated.
- Tensor metadata and dispatch events decrease despite introducing explicit reshaping and transposition.
- Aggregate CPU and GPU activity reductions translate into substantial synchronized wall-clock latency improvements.
- The optimization preserves model parameter count, theoretical attention arithmetic, and persistent KV cache storage capacity.
- Numerical equivalence is preserved within the specified tolerance across all tested configurations.

The experiment demonstrates that improving inference performance does not necessarily require reducing theoretical FLOPs. Reorganizing existing computation into larger batched operations can substantially improve execution efficiency.

## 14. Limitations

- Benchmarks use a small 7.24M-parameter GPT model.
- Experiments use FP32 precision and batch size 1.
- Maximum context length is limited to 256 tokens.
- Performance improvements may differ for larger models, higher batch sizes, different precisions, and different GPU architectures.
- Profiler operator counts do not directly represent CUDA kernel launch counts.
- Operator memory attribution does not directly measure HBM traffic or peak GPU memory.
- Comprehensive multi-step generation and context rollover correctness remain to be evaluated.
- End-to-end generation throughput and cumulative speedup remain to be measured.
- Further execution timeline analysis is required to isolate the exact contribution of CPU dispatch overhead, GPU utilization, and synchronization.

## 15. Repository Structure

```text
Vectorized_Attention/
├── scripts/
│   └── run_experiments.py
│
├── results/
│   ├── correctness.csv
│   ├── multi_token_correctness.csv
│   ├── latency_benchmark.csv
│   ├── operator_profile_255.csv
│   ├── operator_comparison_255.csv
│   ├── profiling_summary_255.csv
│   └── optimization_summary.csv
│
└── README.md
```

### Model Implementations

- [Baseline — Optimized Mask GPT](../v4_withOptimizedMask.py)
- [Vectorized Attention GPT](../v5_withVectorizedAttention.py)

### Experimental Results

- [Prefill and single-token correctness](results/correctness.csv)
- [Multi-token correctness](results/multi_token_correctness.csv)
- [Synchronized latency benchmark](results/latency_benchmark.csv)
- [Complete operator profile](results/operator_profile_255.csv)
- [Operator comparison](results/operator_comparison_255.csv)
- [Aggregate profiling summary](results/profiling_summary_255.csv)
- [Optimization summary](results/optimization_summary.csv)

## Status

**Completed — Implementation, Numerical Verification, Benchmarking and Operator Analysis**

Vectorized multi-head attention achieves a 56.83% average synchronized GPU decode latency reduction, up to 2.330x decode speedup, and a 59.45% reduction in recorded ATen events while preserving numerical correctness within the tested tolerance.
