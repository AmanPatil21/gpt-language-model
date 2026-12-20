import torch
import time
import statistics
import pandas as pd
from contextlib import nullcontext
from torch.nn.attention import SDPBackend, sdpa_kernel

def sdpa_benchmark(fused, sdpa, vocab_size, device,output_dir) :
    fused.eval() 
    sdpa.eval()
    configs = [("Manual" , fused , None) , ("Math", sdpa,SDPBackend.MATH) ,
              ("Efficient" , sdpa, SDPBackend.EFFICIENT_ATTENTION)]
    results = []
    with torch.no_grad() :
        for context in [32, 64,128, 255] :
            idx = torch.randint(0,vocab_size, (1,context) , device= device)
            next_idx = torch.randint(0,vocab_size, (1,1) , device= device)

            timing = {
                mode : {
                    "prefill" : [] ,
                    "decode" : []
                }
                 for mode ,_,_ in configs
            }
            for i in range(36) :
                offset = i% len(configs)
                ordered = configs[:offset] + configs[offset:]
                for mode , model , backend in ordered :
                    model.set_cache(False)
                    backend_context = (
                        sdpa_kernel(backend)
                        if backend is not None 
                        else nullcontext()
                    )
                    with backend_context :
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        logits = model.prefill(idx)
                        torch.cuda.synchronize()
                        prefill_ms = (time.perf_counter() - start) * 1000
                        del logits
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        logits = model.decode(next_idx)
                        torch.cuda.synchronize()
                        decode_ms = (time.perf_counter() - start) * 1000
                        del logits
                    if i>=6 :
                        timing[mode]["prefill"].append(prefill_ms)
                        timing[mode]["decode"].append(decode_ms)
                    model.set_cache(False)
            baseline_prefill = statistics.median(timing["Manual"]["prefill"])
            baseline_decode = statistics.median(timing["Manual"]["decode"])
            for mode in timing:
                prefill_latency = statistics.median(timing[mode]["prefill"])
                decode_latency = statistics.median(timing[mode]["decode"])

                results.append({
                    "Context length" : context ,
                    "Mode" : mode ,
                    "Prefill Latency (ms)": prefill_latency ,
                    "Decode Latency (ms)" : decode_latency,
                    "Prefill Speedup" : baseline_prefill/prefill_latency,
                    "Decode Speedup" : baseline_prefill/decode_latency,
                    "Prefill Tokens/sec" : context * 1000/ prefill_latency ,
                    "Decode Tokens/sec" : 1000/decode_latency,
                    "Prefill latency Reduction (%)" : (baseline_prefill - prefill_latency) / baseline_prefill * 100 ,
                    "Decode Latency Reduction (%)" : (baseline_decode - decode_latency)/ baseline_decode * 100  
                })
    df_latency = pd.DataFrame(results)
    df_latency.to_csv(output_dir/"results/latency_benchmark.csv",index= False)
    display(df_latency.round(3))
    return df_latency



def benchmark_sdpa_memory(
    fused, sdpa, vocab_size, device, output_dir
):
    configs = [
        ("Manual", fused, None),
        ("Math", sdpa, SDPBackend.MATH),
        ("Efficient", sdpa, SDPBackend.EFFICIENT_ATTENTION)
    ]

    results = []

    fused.eval()
    sdpa.eval()

    fused.set_cache(False)
    sdpa.set_cache(False)

    with torch.no_grad():

        for context in [32, 64, 128, 255]:

            idx = torch.randint(
                0, vocab_size, (1, context),
                device=device
            )

            next_idx = torch.randint(
                0, vocab_size, (1, 1),
                device=device
            )

            for mode, model, backend in configs:

                backend_context = (
                    sdpa_kernel(backend)
                    if backend is not None
                    else nullcontext()
                )

                model.set_cache(False)

                with backend_context:

                    # Warmup
                    for _ in range(5):
                        model.prefill(idx)
                        model.decode(next_idx)
                        model.set_cache(False)

                    for stage in ["Prefill", "Decode"]:

                        if stage == "Prefill":
                            model.set_cache(False)

                        torch.cuda.synchronize()

                        baseline = torch.cuda.memory_allocated()

                        torch.cuda.reset_peak_memory_stats()

                        if stage == "Prefill":
                            logits = model.prefill(idx)
                        else:
                            logits = model.decode(next_idx)

                        torch.cuda.synchronize()

                        peak = torch.cuda.max_memory_allocated()
                        allocated = torch.cuda.memory_allocated()

                        results.append({
                            "Context Length": context,
                            "Mode": mode,
                            "Stage": stage,

                            "Baseline Memory (MiB)":
                                baseline / 1024**2,

                            "Peak Memory (MiB)":
                                peak / 1024**2,

                            "Allocated After Forward (MiB)":
                                allocated / 1024**2,

                            "Extra GPU Memory (MiB)":
                                (peak - baseline) / 1024**2,

                            "Peak Minus Final Memory (MiB)":
                                (peak - allocated) / 1024**2
                        })

                        del logits

                model.set_cache(False)

    df_memory = pd.DataFrame(results)

    df_memory.to_csv(
        output_dir / "results/memory_benchmark.csv",
        index=False
    )

    display(df_memory.round(4))

    return df_memory