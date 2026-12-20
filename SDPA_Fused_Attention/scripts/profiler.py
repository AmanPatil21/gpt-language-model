import torch
import pandas as pd
import json

from contextlib import nullcontext
from torch.profiler import profile, ProfilerActivity
from torch.nn.attention import SDPBackend, sdpa_kernel


def spda_profiller(model1, model2, vocab_size, device, oiutput_dir) :
    context = 255
    results=[]
    kernel_results= []
    configs = [("Manual" , model1 , None),
              ("Math" , model2 , SDPBackend.MATH) ,
              ("Effiient" , model2 , SDPBackend.EFFICIENT_ATTENTION)]
    idx = torch.randint(0,vocab_size, (1, context) , device= device)
    next_idx =torch.randint(0,vocab_size , (1,1) , device= device)
    trace_dir = output_dir/"results"/ "traces"
    trace_dir.mkdir(parents=True , exist_ok= True)

    model1.set_cache(False)
    model2.set_cache(False)

    with torch.no_grad():
        for mode , model, backend in configs :
            model.eval()
            model.set_cache(False)
            backend_context = (
                sdpa_kernel(backend) 
                if backend is not None 
                else nullcontext()
            )
            with backend_context:
                for _ in range(5) :
                    model.prefill(idx)
                    model.decode(next_idx)
                    model.set_cache(False)
                for stage in ["Prefill" , "Decode"] :
                    model.set_cache(False)
                    if stage == "Decode":
                        model.prefill(idx)
                    torch.cuda.synchronize()
                    with profile(activities = [ProfilerActivity.CPU,
                                              ProfilerActivity.CUDA]
                                ,record_shapes= True,
                                profile_memory= True) as prof :
                        if stage == "Prefill" :
                            logits = model.prefill(idx)
                        else :
                            logits = model.decode(next_idx)
                        torch.cuda.synchronize()
                    for e in prof.key_averages() :
                        if e.key.startswith("aten::") :
                            results.append({
                                "Context Length" : context ,
                                "Mode" : mode ,
                                "Stage" : stage ,
                                "Operation": e.key,
                                "CPU Total (ms)" : e.cpu_time_total/1000,
                                "Self CPU (ms)" : e.self_cpu_time_total/1000,
                                "GPU Total (ms)" : e.device_time_total/1000 ,
                                "Self GPU (ms)" : e.self_device_time_total/1000,
                                "GPU Memory (KiB)" : e.device_memory_usage/1024,
                                "Self GPU Memory (KiB)" : e.self_device_memory_usage/1024,
                                "Calls" : e.count
                            })
                    trace_path = trace_dir / (
                    f"{mode}_{stage}_{context}.json")
                    prof.export_chrome_trace(str(trace_path))
                    with open(trace_path, "r") as f:
                        trace = json.load(f)
                    kernel_events = [
                        e for e in trace["traceEvents"]
                        if e.get("cat") == "kernel" 
                        and e.get("ph") == "X"
                    ]
                    kernel_results.append({
                        "Context Length": context,
                        "Mode": mode,
                        "Stage": stage,
                        "CUDA Kernel Executions": len(kernel_events)
                    })

                    del logits
                    model.set_cache(False)
    df_profiler = pd.DataFrame(results)
    df_kernels = pd.DataFrame(kernel_results)
    # Aggregate self CPU and GPU time
    df_summary = (
        df_profiler.groupby(
            ["Context Length", "Stage", "Mode"],
            sort=False
        )[
            ["Self CPU (ms)", "Self GPU (ms)", "Calls"]
        ]
        .sum()
        .reset_index()
    )
    df_summary = df_summary.merge(
        df_kernels,
        on=["Context Length", "Stage", "Mode"]
    )
    # Save complete results
    df_profiler.to_csv(
        output_dir / f"results/operator_profile_{context}.csv",
        index=False
    )
    df_summary.to_csv(
        output_dir / f"results/profiling_summary_{context}.csv",
        index=False
    )
    display(df_summary.round(3))
    return df_profiler, df_summary

