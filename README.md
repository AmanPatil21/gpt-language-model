# GPT Language Model — LLM Inference & Performance Engineering

A 7.24M-parameter GPT-style Transformer implemented from scratch using PyTorch, focused on LLM inference optimization, GPU performance profiling, memory efficiency, and autoregressive decoding.

This project investigates how computational complexity, GPU execution, memory management, and operator dispatch overhead affect real-world inference performance through systematic benchmarking and incremental optimization.

## Performance Highlights

| Metric | Result |
|---|---:|
| Model parameters | 7.24M |
| Maximum CPU generation speedup | 2.57x |
| Maximum GPU activity speedup | 3.02x |
| GPU operator activity time reduction | 66.9% |
| KV cache memory growth | 12 KiB/token |
| Identified cache allocation amplification | 256x |
| Static KV concatenation allocation reduction | 99.8% |
| Static KV concatenation call reduction | 88.9% |
| Static KV cache-update payload write reduction | 256x |
| Selected cache-related GPU activity reduction | 30.3% |
| Static KV cache-update complexity | O(T) to O(1) |

GPU activity speedup measures aggregate ATen-attributed GPU execution time, not end-to-end inference latency.

Static KV caching eliminates repeated cache allocations and reduces memory movement while preserving numerical correctness. Actual GPU decode latency improvement has not yet been demonstrated.

## Model Architecture

The model implements a decoder-only Transformer architecture from scratch without relying on pretrained Transformer implementations.

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Trainable parameters | 7,242,305 |
| Transformer layers | 4 |
| Attention heads per layer | 4 |
| Embedding dimension | 384 |
| Attention head dimension | 96 |
| Maximum context length | 256 |
| Vocabulary size | 65 |
| Precision | FP32 |
| Inference batch size | 1 |

### Implemented Components

- Character-level tokenization
- Token and learned positional embeddings
- Causal multi-head self-attention
- Query, key, and value projections
- Feed-forward neural networks
- Residual connections and layer normalization
- Autoregressive token generation
- Dynamic key-value caching
- Independent prefill and decode execution

## Implemented Features

- [x] GPT Transformer implementation from scratch
- [x] Autoregressive text generation
- [x] Dynamic KV caching
- [x] CPU and GPU inference benchmarking
- [x] Separate prefill and decode execution
- [x] CPU and CUDA operator-level profiling
- [x] GPU memory profiling
- [x] Cached vs. uncached inference comparison
- [x] Numerical correctness verification
- [x] Baseline performance documentation
- [x] Static KV caching with preallocated buffers
- [x] In-place KV cache updates
- [x] Cache capacity and position tracking
- [x] Cache storage address stability verification
- [x] Uncached vs dynamic vs static numerical correctness verification
- [x] Static KV cache latency benchmarking
- [x] Static vs dynamic operator-level profiling
- [x] Cache allocation overhead analysis


## Performance Benchmarking

### 1. CPU Generation Performance

Initial local CPU benchmarks were performed by generating 64 new tokens across multiple prompt lengths.

| Prompt Length | Uncached (tokens/sec) | Cached (tokens/sec) | Speedup |
|---:|---:|---:|---:|
| 1 | 83.65 | 147.55 | 1.76× |
| 16 | 116.46 | 150.54 | 1.29× |
| 64 | 82.45 | 143.88 | 1.74× |
| 128 | 54.74 | 140.71 | 2.57× |

Dynamic KV caching achieves up to **2.57× CPU generation speedup** by avoiding redundant key and value computation.

These measurements were collected during initial local experiments.

### 2. GPU Prefill Profiling

Prefill performance was evaluated across different prompt lengths to understand computational scaling, temporary memory requirements, and persistent KV cache storage.

| Prompt Length | GPU Activity (ms) | Additional Peak Memory (MiB) | KV Cache (MiB) |
|---:|---:|---:|---:|
| 32 | 2.415 | 1.032 | 0.375 |
| 64 | 2.676 | 2.063 | 0.750 |
| 128 | 3.461 | 4.126 | 1.500 |
| 256 | 4.578 | 8.752 | 3.000 |

**Key observations:**

- Matrix multiplication dominates recorded prefill GPU activity.
- KV cache memory grows linearly with prompt length.
- Materialized attention tensors introduce quadratic memory requirements.
- Larger prompts increase total GPU computation and temporary memory requirements.

Detailed results: [Prefill profiling](prefill/)

### 3. Cached vs. Uncached Decode Profiling

Single-token decoding was profiled using identical model weights, context tokens, and next-token inputs.

- **Uncached:** Recomputes the complete context and the new token.
- **Cached:** Processes only the new token using previously stored keys and values.

#### GPU Activity Comparison

| Context Length | Uncached GPU (ms) | Cached GPU (ms) | Speedup | Reduction |
|---:|---:|---:|---:|---:|
| 32 | 2.530 | 1.396 | 1.812× | 44.8% |
| 64 | 2.792 | 1.429 | 1.954× | 48.8% |
| 128 | 3.607 | 1.448 | 2.491× | 59.9% |
| 255 | 4.402 | 1.458 | 3.020× | 66.9% |

KV caching reduces aggregate GPU operator activity time by up to **66.9%**, with computational savings increasing at longer context lengths.

#### CPU Activity Comparison

| Context Length | Uncached CPU (ms) | Cached CPU (ms) | Additional CPU Activity |
|---:|---:|---:|---:|
| 32 | 8.068 | 10.385 | 28.7% |
| 64 | 8.326 | 8.997 | 8.1% |
| 128 | 8.455 | 10.914 | 29.1% |
| 255 | 7.904 | 8.704 | 10.1% |

Despite reducing GPU computation, the dynamic cache implementation introduces additional CPU activity associated with tensor operations and cache management.

#### ATen Operator Calls

| Context Length | Uncached | Cached |
|---:|---:|---:|
| 32 | 1362 | 1558 |
| 64 | 1362 | 1558 |
| 128 | 1362 | 1558 |
| 255 | 1314 | 1558 |

These counts represent recorded ATen events, not individual CUDA kernel launches.

Detailed results: [Decode profiling summary](decoding/profiling_summary.csv)

### 4. Actual GPU Decode Latency

Wall-clock latency was measured independently of profiler instrumentation using CUDA synchronization, five warm-up iterations, and twenty measured iterations per configuration.

| Context Length | Uncached (ms) | Cached (ms) | Speedup |
|---:|---:|---:|---:|
| 32 | 8.932 | 10.041 | 0.890× |
| 64 | 8.912 | 10.797 | 0.825× |
| 128 | 8.883 | 9.936 | 0.894× |
| 255 | 8.177 | 10.155 | 0.805× |

Despite reducing recorded GPU activity substantially, the baseline dynamic KV cache implementation increases actual GPU decode latency.

This highlights an important inference engineering challenge:

**Reducing computational complexity does not necessarily translate into lower inference latency.**

Potential contributors include CPU dispatch overhead, repeated memory allocation, cache management, small GPU operations, and inefficient execution of single-token workloads.

Detailed results: [Latency benchmark](decoding/latency_benchmark.csv)

## Performance Bottleneck Analysis

### 1. Dynamic KV Cache Allocation

The initial KV cache implementation extends cached tensors using concatenation:

```python
self.k_cache = torch.cat(
    [self.k_cache, k], dim=1
)

self.v_cache = torch.cat(
    [self.v_cache, v], dim=1
)
```

Although each decoding step appends only one token, concatenation allocates new tensors and copies existing cached data.

For the current architecture:

```text
KV cache per token
= 2 × layers × heads × head_dimension × bytes_per_element
= 2 × 4 × 4 × 96 × 4
= 12 KiB
```

| Existing Context | Net Cache Growth | New Cache Tensor Size | Allocation Amplification |
|---:|---:|---:|---:|
| 32 | 12 KiB | 396 KiB | 33× |
| 64 | 12 KiB | 780 KiB | 65× |
| 128 | 12 KiB | 1548 KiB | 129× |
| 255 | 12 KiB | 3072 KiB | 256× |

At context length 255, approximately 3 MiB of new cache tensors are allocated to append only 12 KiB of KV data.

The dynamic implementation therefore introduces O(T) cache-update copying complexity for each newly generated token.

### 2. Operator-Level Overhead

Profiling identified several opportunities to reduce repeated tensor operations.

| Operator | Uncached Calls | Cached Calls |
|---|---:|---:|
| Matrix multiplication (mm) | 48 | 48 |
| Linear projection (addmm) | 13 | 13 |
| Batched matrix multiplication (bmm) | 32 | 32 |
| Concatenation (cat) | 4 | 36 |
| Position generation (arange) | 2 | 66 |
| Softmax | 16 | 16 |
| Layer normalization | 9 | 9 |

Major optimization opportunities include:

- Replacing dynamic cache concatenation with in-place updates.
- Eliminating unnecessary single-token causal mask construction.
- Vectorizing independent attention heads.
- Combining separate query, key, and value projections.
- Reducing small operator dispatches through fused operations.

### 3. Matrix Multiplication Performance

At context length 255:

| Operator | Uncached GPU (ms) | Cached GPU (ms) |
|---|---:|---:|
| mm | 1.305 | 0.367 |
| addmm | 1.770 | 0.181 |
| bmm | 0.681 | 0.168 |
| Combined | 3.756 | 0.716 |

KV caching reduces aggregate matrix multiplication GPU activity by approximately 81%, while actual latency remains constrained by additional execution overhead.

## KV Cache Memory Analysis

Persistent KV cache memory grows linearly with sequence length.

| Context Length Before Decode | Cache Before Decode (MiB) | Cache After Decode (MiB) | Growth |
|---:|---:|---:|---:|
| 32 | 0.375 | 0.387 | 12 KiB |
| 64 | 0.750 | 0.762 | 12 KiB |
| 128 | 1.500 | 1.512 | 12 KiB |
| 255 | 2.988 | 3.000 | 12 KiB |

Detailed results: [Memory profiling](decoding/memory_summary.csv)

## Static KV Cache Optimization

Replaced dynamic KV cache concatenation with preallocated memory buffers and in-place updates to eliminate repeated cache allocations and historical KV copying during autoregressive decoding.

### Performance Results

| Metric | Dynamic KV | Static KV | Reduction |
|---|---:|---:|---:|
| Concatenation calls | 36 | 4 | 88.9% |
| Concatenation memory allocation | 3078 KiB | 6 KiB | 99.8% |
| Theoretical cache-update payload writes | 3072 KiB | 12 KiB | 99.6% |
| Selected operator Self GPU time | 0.211 ms | 0.147 ms | 30.3% |
| Decode latency (context 255) | 7.827 ms | 7.918 ms | -1.17% |

### Key Achievements

- Reduced single-token cache-update complexity from O(T) to O(1).
- Eliminated all 32 KV-specific concatenation operations.
- Reduced theoretical cache-update payload writes by 256x at maximum context length.
- Verified stable cache memory addresses across consecutive decoding steps for the tested attention head.
- Preserved identical logits compared to dynamic KV caching across tested context lengths.

Static KV caching improves memory management efficiency but does not demonstrate a wall-clock latency improvement in the current eager PyTorch implementation. Additional tensor indexing and copying overhead remain potential bottlenecks.

Detailed implementation, profiling analysis and experimental results: [Static KV Cache Optimization](Static_KV_Cache/README.md).

## Redundant Decode Mask Optimization

Eliminated unnecessary causal attention mask construction during single-token decoding while preserving masking during prefill and multi-token processing.

### Performance Results

| Metric | Baseline | Optimized | Reduction |
|---|---:|---:|---:|
| Decode latency (context 255) | 11.407 ms | 8.591 ms | 24.69% |
| Aggregate Self CPU time | 10.408 ms | 7.903 ms | 24.07% |
| Aggregate Self GPU time | 1.402 ms | 1.094 ms | 21.97% |
| ATen events | 1654 | 1238 | 25.15% |
| Position generation events | 66 | 2 | 96.97% |

**Key achievements:**

- 24.55% average synchronized GPU decode latency reduction.
- Up to 1.335x decode speedup over the static KV cache baseline.
- Eliminated 416 recorded ATen events per decode step.
- Identical prefill and single-token decode logits across all tested contexts.
- Preserved core attention computation and model architecture.

Detailed implementation, profiling analysis and benchmark results: [Redundant Decode Mask Optimization](Optimized_Mask/README.md).

## Numerical Correctness

Cached and uncached decoding are validated by comparing the final-token logits using identical model weights and input sequences.

```python
torch.testing.assert_close(
    logits_no_cache[:, -1, :],
    logits_cache[:, -1, :],
    rtol=1e-4,
    atol=1e-5
)
```

Single-token numerical correctness checks passed across all tested context lengths.

Correctness verification will be repeated after each subsequent optimization to ensure that performance improvements preserve model behavior within numerical tolerance.

## Profiling Methodology

The experimental pipeline uses PyTorch Profiler to collect:

- CPU total and self execution time
- GPU total and self execution time
- Operator-level memory allocation statistics
- ATen operator counts
- Peak GPU memory allocation
- Persistent KV cache memory
- Incremental GPU memory requirements
- Synchronized wall-clock inference latency
- Tokens per second

### Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Framework | PyTorch 2.11.0 |
| CUDA | 13.0 |
| Precision | FP32 |
| Inference batch size | 1 |
| Environment | Kaggle |
| Warm-up iterations | 5 |
| Latency measurement iterations | 20 |

### Measurement Considerations

- Aggregate GPU operator activity is distinct from wall-clock latency.
- ATen self execution times are used to avoid summing nested inclusive operator times.
- Operator memory statistics do not directly measure HBM traffic.
- ATen event counts do not directly represent CUDA kernel launch counts.
- Prefill, decode, and end-to-end generation are treated as separate workloads.
- Execution timeline analysis is required to isolate the exact contribution of dispatch overhead and GPU idle time.

## Repository Structure
## Repository Structure

```text
gpt-language-model/
│
├── v2.py
├── v2_withCache.py
├── v3_withStaticCache.py
├── input.txt
│
├── prfile_prefill.py
├── profile_decode.py
├── cached_vs_uncached.py
├── latency.py
│
├── prefill/
│   ├── metadata.json
│   ├── summary.csv
│   └── operators_*.csv
│
├── decoding/
│   ├── profiling_summary.csv
│   ├── latency_benchmark.csv
│   ├── memory_summary.csv
│   └── operators_*.xlsx
│
├── static_kv_cache/
│   ├── scripts/
│   │   ├── verify_correctness.py
│   │   ├── verify_cache_stability.py
│   │   ├── benchmark_latency.py
│   │   └── profile_operators.py
│   │
│   ├── results/
│   │   ├── correctness.csv
│   │   ├── cache_stability.csv
│   │   ├── latency_benchmark.csv
│   │   ├── operator_profile_255.csv
│   │   ├── operator_comparison_255.csv
│   │   ├── profiling_summary_255.csv
│   │   └── optimization_summary.csv
│   │
│   └── README.md
│
└── README.md
```

### Source Files

| File | Description |
|---|---|
| v2.py | Initial GPT Transformer implementation |
| v2_withCache.py | Dynamic KV caching and generation benchmarking |
| v3_withStaticCache.py | Static KV caching with preallocated buffers and in-place updates |
| prfile_prefill.py | Prefill operator and memory profiling |
| profile_decode.py | Single-token cached decode profiling |
| cached_vs_uncached.py | Comparative profiling and correctness verification |
| latency.py | Synchronized latency benchmarking |
| prefill/ | Baseline prefill results |
| decoding/ | Baseline decoding results |
| static_kv_cache/ | Static KV cache experiments, verification, profiling and benchmark results |

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/AmanPatil21/gpt-language-model.git

cd gpt-language-model
```

### Install Dependencies

Install PyTorch according to the target hardware configuration using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
pip install pandas openpyxl
```

### Run the Generation Benchmark

```bash
python v2_withCache.py
```

The current local generation script selects Apple MPS when available and otherwise runs on CPU.

The CUDA profiling scripts were developed in a Kaggle notebook environment and require the model definitions and associated variables to be initialized before execution. They are not yet standalone command-line entry points.

The profiling benchmarks evaluate model execution performance rather than trained language-model quality.

## Optimization Roadmap

### Phase 1 — Baseline Implementation and Profiling

- [x] Transformer implementation from scratch
- [x] Dynamic KV caching
- [x] CPU and GPU inference benchmarking
- [x] Prefill profiling
- [x] Decode profiling
- [x] GPU memory analysis
- [x] Cached vs. uncached latency comparison
- [x] Performance bottleneck identification

### Phase 2 — Inference Optimization

- [x] Static KV cache with in-place updates
- [x] Static cache single-token correctness verification
- [x] Cache storage address stability verification
- [x] Static vs dynamic latency benchmarking
- [x] Static vs dynamic operator profiling
- [ ] Multi-step numerical correctness and context rollover verification
- [ ] Static cache end-to-end generation benchmarking
- [ ] Eliminate unnecessary decode attention masks
- [ ] Vectorized multi-head attention
- [ ] Fused QKV projections
- [ ] PyTorch Scaled Dot-Product Attention
- [ ] FlashAttention


### Phase 3 — Advanced Inference Engineering

- [ ] Continuous batching
- [ ] PagedAttention
- [ ] Prefix caching
- [ ] Low-precision inference and quantization
- [ ] Speculative decoding
- [ ] Triton kernel implementation
- [ ] CUDA kernel optimization
- [ ] NVIDIA Nsight profiling
- [ ] Distributed inference

Each optimization will be independently benchmarked against the established baseline to measure its impact on latency, throughput, GPU execution, and memory efficiency.

## Technology Stack

- Python
- PyTorch
- NVIDIA CUDA runtime
- PyTorch Profiler
- Pandas
- Kaggle GPU

## References

- [Andrej Karpathy — Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [Baseten — Inference Engineering Book](https://www.baseten.co/llm-inference/)
- [How to Scale Your Model — JAX Scaling Book](https://jax-ml.github.io/scaling-book/)
- [PyTorch Profiler Documentation](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [GPU MODE Lectures](https://github.com/gpu-mode/lectures)

## Project Status

**Active Development — Inference Optimization**

The initial Transformer implementation, dynamic KV caching, baseline GPU profiling, and static KV cache implementation are complete.

Static KV caching has successfully eliminated repeated cache allocations, reduced cache-update complexity from O(T) to O(1), and achieved a 99.8% reduction in memory allocation attributed to concatenation while preserving numerical correctness across tested contexts.

Current development focuses on eliminating redundant attention mask construction during single-token decoding, vectorizing attention heads, and fusing QKV projections to reduce operator dispatch overhead and improve actual GPU inference latency.

Remaining static cache validation includes multi-step numerical correctness, context rollover and end-to-end generation benchmarking.
