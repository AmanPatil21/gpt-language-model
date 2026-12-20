import torch
import pandas as pd
from pathlib import Path
from IPython import display
from torch.nn.attention import SDPBackend, sdpa_kernel
from v6_withFusedQKV import FusedQKVGpt
from v7_SDPAttention import SDPAGpt
from profiler import spda_profiller
from benchmark import sdpa_benchmark , benchmark_sdpa_memory
from Optimized_mask.Scripts.verify_correctness import (
    verify_correctness,
    verify_multi_token
)
from torch.nn.attention import SDPBackend, sdpa_kernel

vocab_size = 65
device = torch.device("cuda")
fusedgpt =  FusedQKVGpt(use_cache=False).to(device)
sdpagpt  = SDPAGpt(use_cache=False).to(device)
sdpagpt.load_state_dict(fusedgpt.state_dict(), strict= True)
fusedgpt.eval()
sdpagpt.eval()

print("Baseline Parameter counts" , sum(p.numel() for p in fusedgpt.parameters()))
print("Baseline Parameter counts" , sum(p.numel() for p in sdpagpt.parameters()))

output_dir = Path("/kaggle/working/SDPA_Attention")

(output_dir / "results").mkdir(parents=True, exist_ok=True)
(output_dir / "scripts").mkdir(parents=True, exist_ok=True)

print(type(fusedgpt).__name__)
print(type(fusedgpt.blocks).__name__)
print(type(fusedgpt.blocks[0].sa).__name__)
print(type(sdpagpt).__name__)
print(type(sdpagpt.blocks).__name__)
print(type(sdpagpt.blocks[0].sa).__name__)



with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):

    df_efficient_correctness = verify_correctness(
        fusedgpt,
        sdpagpt,
        vocab_size,
        device,
        output_dir
    )

    df_efficient_multi_token = verify_multi_token(
        fusedgpt,
        sdpagpt,
        vocab_size,
        device,
        output_dir
    )

df_efficient_correctness.to_csv(
    output_dir / "results/efficient_correctness.csv",
    index=False
)

df_efficient_multi_token.to_csv(
    output_dir / "results/efficient_multi_token_correctness.csv",
    index=False
)

df_latency = sdpa_benchmark(
    fusedgpt,
    sdpagpt,
    vocab_size,
    device,
    output_dir
)

df_memory = benchmark_sdpa_memory(
    fusedgpt,
    sdpagpt,
    vocab_size,
    device,
    output_dir
)

df_profiler, df_summary = spda_profiller(
    fusedgpt,
    sdpagpt,
    vocab_size,
    device,
    output_dir
)


selected_ops = [
    # Matrix multiplications
    "aten::mm",
    "aten::bmm",
    "aten::addmm",
    "aten::matmul",

    # Attention computation
    "aten::_softmax",
    "aten::softmax",
    "aten::_safe_softmax",
    "aten::mul",
    "aten::div",

    # Masking
    "aten::masked_fill",
    "aten::masked_fill_",
    "aten::tril",
    "aten::eq",
    "aten::where",

    # Memory and tensor layout
    "aten::copy_",
    "aten::clone",
    "aten::contiguous",
    "aten::empty",
    "aten::empty_like",
    "aten::reshape",
    "aten::view",
    "aten::transpose",
    "aten::as_strided"
]

selected = df_profiler[
    df_profiler["Operation"].isin(selected_ops)
    |
    df_profiler["Operation"].str.contains(
        "attention", case=False
    )
]

df_comparison = selected.pivot_table(
    index=["Stage", "Operation"],
    columns="Mode",
    values=[
        "Self CPU (ms)",
        "Self GPU (ms)",
        "Self GPU Memory (KiB)",
        "Calls"
    ],
    aggfunc="sum",
    fill_value=0
)

df_comparison.to_csv(
    output_dir / "results/operator_comparison_255.csv"
)




print("PREFILL OPERATOR COMPARISON")

display(
    df_comparison.loc["Prefill"].round(3)
)

print("DECODE OPERATOR COMPARISON")

display(
    df_comparison.loc["Decode"].round(3)
)



results = []

# Correct inconsistent naming
for df in [df_latency, df_memory, df_summary]:
    df["Mode"] = df["Mode"].replace(
        "Effiient", "Efficient"
    )


def add_metric(stage, metric, baseline, optimized, unit):
    results.append({
        "Stage": stage,
        "Metric": metric,
        "Baseline": baseline,
        "Optimized": optimized,
        "Unit": unit,
        "Reduction (%)": (
            (baseline - optimized) / baseline * 100
            if baseline != 0 else float("nan")
        )
    })


for stage in ["Prefill", "Decode"]:

    # Latency
    latency_col = f"{stage} Latency (ms)"

    latency = df_latency.groupby("Mode")[latency_col].mean()

    add_metric(
        stage,
        "Average latency",
        latency["Manual"],
        latency["Efficient"],
        "ms"
    )

    # Operator profiling
    summary = df_summary[
        df_summary["Stage"] == stage
    ].set_index("Mode")

    for metric, unit in [
        ("Self CPU (ms)", "ms"),
        ("Self GPU (ms)", "ms"),
        ("Calls", "calls"),
        ("CUDA Kernel Executions", "kernels")
    ]:
        add_metric(
            stage,
            metric,
            summary.loc["Manual", metric],
            summary.loc["Efficient", metric],
            unit
        )

    # GPU memory at context 255
    memory = df_memory[
        (df_memory["Stage"] == stage)
        &
        (df_memory["Context Length"] == 255)
    ].set_index("Mode")

    for metric in [
        "Peak Memory (MiB)",
        "Extra GPU Memory (MiB)",
        "Peak Minus Final Memory (MiB)"
    ]:
        add_metric(
            stage,
            metric,
            memory.loc["Manual", metric],
            memory.loc["Efficient", metric],
            "MiB"
        )


df_optimization = pd.DataFrame(results)

display(df_optimization.round(3))

df_optimization.to_csv(
    output_dir / "results/optimization_summary.csv",
    index=False
)