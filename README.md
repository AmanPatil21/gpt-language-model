# GPT Language Model — LLM Inference & Performance Engineering

A 7.24M-parameter GPT-style Transformer implemented from scratch using PyTorch, focused on LLM inference optimization, GPU performance profiling, memory efficiency, and autoregressive decoding.

This project investigates how computational complexity, GPU execution, memory management, and operator dispatch overhead affect real-world inference performance through systematic benchmarking and incremental optimization.

## Performance Highlights

| Metric | Result |
|---|---:|
| Model parameters | 7.24M |
| Maximum CPU generation speedup | 2.57x |
| Maximum GPU operator activity speedup from KV caching | 3.02x |
| GPU operator activity reduction from KV caching | 66.9% |
| KV cache memory growth | 12 KiB/token |
| Static KV cache-update complexity | O(T) to O(1) |
| Static KV concatenation allocation reduction | 99.8% |
| Static KV cache-update payload write reduction | 256x |
| Maximum synchronized GPU decode speedup from mask elimination | 1.335x |
| Average decode latency reduction from mask elimination | 24.55% |
| Aggregate Self CPU activity reduction from mask elimination | 24.07% |
| Aggregate Self GPU activity reduction from mask elimination | 21.97% |
| Total ATen event reduction from mask elimination | 25.15% |
| Recorded ATen events eliminated per decode step | 416 |

GPU operator activity speedup measures aggregate ATen-attributed GPU execution time, not end-to-end inference latency.

The reported 24.55% decode latency improvement is measured against the static KV cache baseline using synchronized CUDA wall-clock measurements.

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
- [x] Redundant single-token decode mask elimination
- [x] Prefill and single-token numerical correctness verification
- [x] Synchronized GPU decode latency optimization
- [x] Comparative ATen operator profiling
- [x] Aggregate CPU and GPU activity analysis
- [x] Operator-level memory allocation analysis
- [x] Reusable correctness verification functions
- [x] Reusable latency benchmarking functions
- [x] Reusable operator profiling functions
- [x] Modular experimental execution pipeline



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

```text
gpt-language-model/
│
├── v2.py
├── v2_withCache.py
├── v3_withStaticKVCache.py
├── v4_withOptimizedMask.py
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
├── Static_KV_Cache/
│   ├── scripts/
│   │   ├── verify_correctness.py
│   │   ├── verify_cache_stability.py
│   │   ├── benchmark_latency.py
│   │   └── profile_operators.py
│   ├── results/
│   └── README.md
│
├── Optimized_Mask/
│   ├── scripts/
│   │   ├── run_experiments.py
│   │   ├── verify_correctness.py
│   │   ├── benchmark_latency.py
│   │   └── profile_operators.py
│   │
│   ├── results/
│   │   ├── correctness.csv
│   │   ├── multi_token_correctness.csv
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

### Model Implementation Versions

| File | Description |
|---|---|
| v2.py | Initial GPT Transformer implementation |
| v2_withCache.py | Dynamic KV caching and autoregressive generation |
| v3_withStaticKVCache.py | Static KV caching with preallocated buffers and in-place updates |
| v4_withOptimizedMask.py | Static KV caching with redundant single-token attention mask elimination |

### Experimental Pipeline

The experimental pipeline is organized into reusable functions that support incremental inference optimization.

| Script | Responsibility |
|---|---|
| verify_correctness.py | Prefill, single-token and multi-token numerical verification |
| benchmark_latency.py | Synchronized CUDA latency benchmarking |
| profile_operators.py | Operator execution time, memory allocation and aggregate profiling |
| run_experiments.py | Model initialization and sequential experimental execution |

Each optimization maintains independent experimental results, allowing incremental performance comparisons without modifying historical benchmarks.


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

## Optimization Summary

| Optimization | Primary Objective | Key Result | Wall-Clock Performance |
|---|---|---|---|
| Dynamic KV Cache | Eliminate redundant K/V computation | Up to 66.9% reduction in GPU operator activity | Up to 2.57x CPU generation speedup; GPU decode latency improvement not demonstrated |
| Static KV Cache | Eliminate repeated cache allocations and historical KV copying | 99.8% reduction in concatenation allocations | No demonstrated latency improvement |
| Redundant Decode Mask Elimination | Remove unnecessary tensor operations during decoding | 416 fewer ATen events per decode step | 24.55% average GPU decode latency reduction |
| Vectorized Multi-Head Attention | Reduce independent attention head operations | Pending | Pending |
| Fused QKV Projections | Reduce projection operation dispatches | Pending | Pending |
| PyTorch SDPA | Optimize attention execution | Pending | Pending |
| FlashAttention | Reduce attention memory traffic | Pending | Pending |

Each optimization is evaluated independently using equivalent model weights, numerical correctness verification, synchronized latency measurements and operator-level profiling.

Performance measurements are relative to the corresponding experimental baseline. Speedups from different experimental sessions are not directly multiplied or treated as cumulative improvements.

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
- [x] Static KV cache allocation analysis
- [x] Eliminate redundant single-token attention masks
- [x] Comparative latency and operator profiling
- [x] Modular experimental execution pipeline
- [ ] Vectorized multi-head attention
- [ ] Fused QKV projections
- [ ] PyTorch Scaled Dot-Product Attention
- [ ] FlashAttention
- [ ] Final cumulative performance benchmarking
- [ ] Comprehensive end-to-end generation and context rollover verification

### Phase 3 — Production Inference Engines

- [ ] Hugging Face inference baseline
- [ ] vLLM inference engine
- [ ] PagedAttention
- [ ] Continuous batching
- [ ] SGLang inference engine
- [ ] RadixAttention and prefix caching
- [ ] Concurrent request benchmarking
- [ ] TTFT, TPOT and throughput analysis

### Phase 4 — Advanced Inference Engineering

- [ ] Low-precision inference and quantization
- [ ] KV cache quantization
- [ ] Speculative decoding
- [ ] Triton kernel implementation
- [ ] CUDA kernel optimization
- [ ] NVIDIA Nsight profiling
- [ ] Distributed inference

Each optimization will be independently benchmarked to evaluate its impact on numerical correctness, latency, throughput, GPU execution and memory efficiency.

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

The initial GPT Transformer implementation, dynamic KV caching, baseline performance profiling, static KV caching and redundant single-token decode mask elimination have been implemented.

### Latest Achievements

- Reduced static KV concatenation memory allocations by 99.8%.
- Reduced single-token cache-update complexity from O(T) to O(1).
- Achieved 24.55% average synchronized GPU decode latency reduction through redundant mask elimination.
- Reduced aggregate CPU operator activity by 24.07%.
- Reduced aggregate GPU operator activity by 21.97%.
- Eliminated 416 recorded ATen events per decoding step.
- Preserved numerical correctness across tested prefill and single-token decode workloads.
- Developed reusable experimental functions for correctness verification, latency benchmarking and GPU profiling.

### Current Development

The next optimization focuses on vectorized multi-head attention, replacing independently executed attention heads with batched tensor operations.

Subsequent development will investigate fused QKV projections, optimized attention backends, memory-efficient attention algorithms and production inference engines.
