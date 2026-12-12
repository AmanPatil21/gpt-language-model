import torch
import pandas as pd
from torch.profiler import profile, ProfilerActivity
import time
import statistics
from pathlib import Path
from IPython.display import display

vocab_size = 65  # Replace with your actual vocabulary size
def profile_operators(model1, model2, vocab_size,device, output_dir) :
    results=[]
    context = 255
    idx = torch.randint(0, vocab_size, (1, context) , device= device)
    next_idx = torch.randint(0,vocab_size , (1,1), device=device)
    models = [("Baseline" , model1) , ("Optimized" , model2)]
    with torch.no_grad() :
        for mode , model in models :
            model.eval()
            model.set_cache(False)
            for _ in range(0,5) :
                model.prefill(idx)
                model.decode(next_idx)
                model.set_cache(False)
                
            model.prefill(idx)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA] , 
                        record_shapes= True , profile_memory=True)  as prof :
                logits = model.decode(next_idx)
                torch.cuda.synchronize()

            for e in prof.key_averages() :
                if e.key.startswith("aten::") :
                    results.append({
                        "Mode" :  mode ,
                        "Operation": e.key,
                        "Self CPU (ms)": e.self_cpu_time_total/1000 ,
                        "Self GPU (ms)" : e.self_device_time_total/1000 ,
                        "Self GPU Memory (KiB)" : e.self_device_memory_usage/1024 ,
                        "Calls" : e.count
                    })
            del logits
            model.set_cache(False)
    df_profiler = pd.DataFrame(results)
    df_profiler.to_csv(
        output_dir / "results/operator_profile_255.csv",
        index=False
    )
    operators = [
    "aten::arange",
    "aten::le",
    "aten::bitwise_not",
    "aten::masked_fill",
    "aten::masked_fill_",
    "aten::unsqueeze",
    "aten::slice",
    "aten::as_strided",
    "aten::copy_",
    "aten::cat",
    "aten::mm",
    "aten::bmm",
    "aten::_softmax"
    ]
    df_comparison = df_profiler[
        df_profiler["Operation"].isin(operators)
    ].pivot(
        index="Operation",
        columns="Mode",
        values=[
            "Self CPU (ms)",
            "Self GPU (ms)",
            "Self GPU Memory (KiB)",
            "Calls"
        ]
    ).fillna(0)
    display(df_comparison.round(3))

    df_export = df_comparison.copy()

    df_export.columns = [
        f"{metric}_{mode}"
        for metric, mode in df_export.columns
    ]
    
    df_export.reset_index().to_csv(
        output_dir / "results/operator_comparison_255.csv",
        index=False
    )
    df_summary = df_profiler.groupby("Mode")[
    [
        "Self CPU (ms)",
        "Self GPU (ms)",
        "Calls"
        ]
    ].sum()
    
    display(df_summary.round(3))
    
    df_summary.to_csv(
        output_dir / "results/profiling_summary_255.csv"
    )

    return df_profiler, df_comparison, df_summary