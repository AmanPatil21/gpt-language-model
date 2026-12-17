from pathlib import Path
import torch
from pathlib import Path
from v4_withOptimizedMask import OptimizedGpt
from V5_VectorizedGPT import VectorizedGpt
from V5_VectorizedGPT import transfer_weights
from IPython import display
from Optimized_mask.Scripts.benchmark_latency import latency_benchmarking
from Optimized_mask.Scripts.profile_operators import profile_operators
from Optimized_mask.Scripts.verify_correctness import (
    verify_correctness,
    verify_multi_token
)

device = torch.device("cuda")
print(device)
vocab_size = 65 
optimized = OptimizedGpt(use_cache=False).to(device)
vectorized = VectorizedGpt(use_cache=False).to(device)
transfer_weights(optimized , vectorized)

optimized.eval()
vectorized.eval()

print("Basline Parameter :" , sum(p.numel() for p in optimized.parameters()))
print("Vectorized Parameter :" , sum(p.numel() for p in vectorized.parameters()))

output_dir = Path("/kaggle/working/Vectorized_Attention")

(output_dir / "results").mkdir(parents=True, exist_ok=True)
(output_dir / "scripts").mkdir(parents=True, exist_ok=True)

df_correctness = verify_correctness(
    optimized,
    vectorized,
    vocab_size,
    device,
    output_dir
)

df_multi_token = verify_multi_token(
    optimized,
    vectorized,
    vocab_size,
    device,
    output_dir
)

df_latency = latency_benchmarking(
    optimized,
    vectorized,
    vocab_size,
    device,
    output_dir
)

df_profiler, df_comparison, df_summary = profile_operators(
    optimized,
    vectorized,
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