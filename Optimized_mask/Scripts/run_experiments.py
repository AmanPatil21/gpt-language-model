import torch
from pathlib import Path

from Optimized_mask.Scripts.verify_correctness import (
    verify_correctness,
    verify_multi_token
)

from Optimized_mask.Scripts.benchmark_latency import latency_benchmarking
from Optimized_mask.Scripts.profile_operators import profile_operators

from v3_withStaticKVCache import StaticGPT
from v4_withOptimizedMask import OptimizedGpt


def run_experiments(output_dir):

    # 1. Initialize configuration
    device = torch.device("cuda")
    vocab_size = 65

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    torch.manual_seed(42)

    output_dir = Path(output_dir)

    (output_dir / "results").mkdir(
        parents=True, exist_ok=True
    )

    # 2. Initialize models
    staticGpt = StaticGPT(use_cache=False).to(device)
    optimized = OptimizedGpt(use_cache=False).to(device)

    # Ensure identical model weights
    optimized.load_state_dict(staticGpt.state_dict())

    staticGpt.eval()
    optimized.eval()

    staticGpt.set_cache(False)
    optimized.set_cache(False)

    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"Baseline: {type(staticGpt).__name__}")
    print(f"Optimized: {type(optimized).__name__}")

    # 3. Numerical correctness
    print("\n===== Numerical Correctness =====\n")

    df_correctness = verify_correctness(
        staticGpt,
        optimized,
        vocab_size,
        device,
        output_dir
    )

    # 4. Multi-token correctness
    print("\n===== Multi-Token Correctness =====\n")

    df_multi_token = verify_multi_token(
        staticGpt,
        optimized,
        vocab_size,
        device,
        output_dir
    )

    # 5. Latency benchmarking
    print("\n===== Latency Benchmarking =====\n")

    df_latency = latency_benchmarking(
        staticGpt,
        optimized,
        device,
        output_dir
    )

    # 6. Operator profiling
    print("\n===== Operator Profiling =====\n")

    df_profiler, df_comparison, df_summary = profile_operators(
        staticGpt,
        optimized,
        device,
        output_dir
    )

    print("\n===== All Experiments Completed =====")
    print(f"Results saved to: {output_dir / 'results'}")

    return {
        "correctness": df_correctness,
        "multi_token": df_multi_token,
        "latency": df_latency,
        "operator_profile": df_profiler,
        "operator_comparison": df_comparison,
        "profiling_summary": df_summary
    }


if __name__ == "__main__":
    output_dir = Path("results")
    run_experiments(output_dir)