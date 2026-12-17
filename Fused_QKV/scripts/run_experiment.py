import torch
from pathlib import Path
import pandas as pd
from IPython import display
from v5_vectorizeQKV import VectorizedGpt
from v6_withFusedQKV import FusedQKVGpt , transfer_weights , n_embd , n_layer , block_size
from Optimized_mask.Scripts.benchmark_latency import latency_benchmarking
from Optimized_mask.Scripts.profile_operators import profile_operators
from Optimized_mask.Scripts.verify_correctness import (
    verify_correctness,
    verify_multi_token
)

vocab_size = 65
device = torch.device("cuda")
print(device)
vectorized = VectorizedGpt(use_cache=False).to(device)
fused = FusedQKVGpt(use_cache=False).to(device)
transfer_weights(vectorized , fused)

fused.eval()
vectorized.eval()

print("Basline Parameter :" , sum(p.numel() for p in vectorized.parameters()))
print("fused Parameter :" , sum(p.numel() for p in fused.parameters()))

output_dir = Path("/kaggle/working/Fused_Attention")

(output_dir / "results").mkdir(parents=True, exist_ok=True)
(output_dir / "scripts").mkdir(parents=True, exist_ok=True)

df_correctness = verify_correctness(
    vectorized,
    fused,
    vocab_size,
    device,
    output_dir
)

df_multi_token = verify_multi_token(
    vectorized,
    fused,
    vocab_size,
    device,
    output_dir
)

df_latency = latency_benchmarking(
    vectorized,
    fused,
    vocab_size,
    device,
    output_dir
)

df_profiler, df_comparison, df_summary = profile_operators(
    vectorized,
    fused,
    vocab_size,
    device,
    output_dir
)

selected_ops = [
    "aten::mm",
    "aten::addmm",
    "aten::bmm",
    "aten::matmul",
    "aten::_softmax",
    "aten::cat",
    "aten::copy_",
    "aten::slice",
    "aten::as_strided",
    "aten::view",
    "aten::reshape",
    "aten::transpose",
    "aten::contiguous",
    "aten::clone",
    "aten::linear"
]

display(
    df_profiler[
        df_profiler["Operation"].isin(selected_ops)
    ]
)

results = []

baseline = df_profiler[
    df_profiler["Mode"] == "Baseline"
]

optimized = df_profiler[
    df_profiler["Mode"] == "Optimized"
]


def add_metric(metric, b, o, unit):
    results.append({
        "Metric": metric,
        "Baseline": b,
        "Optimized": o,
        "Unit": unit,
        "Reduction %": (
            (b - o) / b * 100
            if b != 0 else float("nan")
        )
    })


def operator_metric(operators, column):
    return (
        baseline.loc[
            baseline["Operation"].isin(operators), column
        ].sum(),
        optimized.loc[
            optimized["Operation"].isin(operators), column
        ].sum()
    )


# Decode latency
context_255 = df_latency[
    df_latency["Context length"] == 255
].iloc[0]

b_col = "VectorizedGpt Latency (ms)"
o_col = "FusedQKVGpt Latency (ms)"

add_metric(
    "Decode latency (context 255)",
    context_255[b_col],
    context_255[o_col],
    "ms"
)

add_metric(
    "Average decode latency",
    df_latency[b_col].mean(),
    df_latency[o_col].mean(),
    "ms"
)


# Aggregate profiler activity
for metric, column, unit in [
    ("Aggregate Self CPU time", "Self CPU (ms)", "ms"),
    ("Aggregate Self GPU time", "Self GPU (ms)", "ms"),
    ("Total ATen events", "Calls", "calls")
]:
    add_metric(
        metric,
        baseline[column].sum(),
        optimized[column].sum(),
        unit
    )


# Operator call comparisons
operator_groups = {
    "QKV projection calls": ["aten::mm"],
    "Linear calls": ["aten::linear"],
    "Matmul calls": ["aten::matmul"],
    "Attention matrix multiplication calls": ["aten::bmm"],
    "Softmax calls": ["aten::_softmax"],
    "KV cache copy calls": ["aten::copy_"],
    "Slice calls": ["aten::slice"],
    "Head concatenation calls": ["aten::cat"],
    "Selected metadata and dispatch events": [
        "aten::reshape",
        "aten::view",
        "aten::transpose",
        "aten::as_strided",
        "aten::linear",
        "aten::matmul"
    ]
}

for metric, operators in operator_groups.items():
    b, o = operator_metric(operators, "Calls")
    add_metric(metric, b, o, "calls")


# QKV projection execution time
for column in ["Self CPU (ms)", "Self GPU (ms)"]:
    b, o = operator_metric(["aten::mm"], column)
    add_metric(f"QKV projection {column}", b, o, "ms")


# Selected operator memory attribution
memory_ops = [
    "aten::mm",
    "aten::addmm",
    "aten::bmm",
    "aten::_softmax",
    "aten::cat"
]

b, o = operator_metric(
    memory_ops,
    "Self GPU Memory (KiB)"
)

add_metric(
    "Selected operator GPU memory attribution",
    b, o, "KiB"
)


# Model architecture metrics
add_metric(
    "Persistent KV cache buffers",
    2 * len(vectorized.blocks),
    2 * len(fused.blocks),
    "buffers"
)

# FP32, batch size 1
cache_capacity = (
    2 * n_layer * block_size * n_embd * 4
) / 1024

add_metric(
    "Persistent KV cache capacity",
    cache_capacity,
    cache_capacity,
    "KiB"
)

add_metric(
    "Model parameters",
    sum(p.numel() for p in vectorized.parameters()),
    sum(p.numel() for p in fused.parameters()),
    "parameters"
)


# Final DataFrame
df_optimization = pd.DataFrame(results)

display(
    df_optimization.style.format({
        "Baseline": "{:,.3f}",
        "Optimized": "{:,.3f}",
        "Reduction %": "{:.2f}%"
    }, na_rep="N/A")
)

df_optimization.to_csv(
    output_dir / "results/optimization_summary.csv",
    index=False
)