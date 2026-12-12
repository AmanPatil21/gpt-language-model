import torch
import pandas as pd
from torch.profiler import profile, ProfilerActivity
import time
import statistics
from pathlib import Path
from IPython.display import display

vocab_size = 65  # Replace with your actual vocabulary size
def latency_benchmarking(model1, model2 , vocab_size, device , output_dir) :
    model1.eval()
    model2.eval()
    model1.set_cache(False)
    model2.set_cache(False)
    results =[]

    with torch.no_grad() :
        for context in [32,64,128, 255] :
            idx = torch.randint(0, vocab_size , (1, context) , device = device)
            next_idx = torch.randint(0, vocab_size, (1,1) , device= device)
            timing ={
                "model1":[],
                "model2" :[]
            }
            for step in range(0,25) :
                models  = [
                    ("model1", model1 ),
                    ("model2" , model2)
                ]
                if step %2 == 1 :
                    models.reverse()
                for mode , model  in models:
                    model.set_cache(False)
                    logits = model.prefill(idx)

                    torch.cuda.synchronize()
                    start = time.perf_counter()

                    logits = model.decode(next_idx)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start)*1000
                    if step  >= 5 :
                        timing[mode].append(elapsed)
                    del logits
                    model.set_cache(False)
            model1Latency = statistics.median(timing["model1"])
            model2Latency = statistics.median(timing["model2"])
            results.append({
                "Context length" : context ,
                f"{type(model1).__name__} Latency (ms)" :  model1Latency ,
                f"{type(model2).__name__} Latency (ms)" : model2Latency ,
                "SpeedUp": model1Latency / model2Latency ,
                "latency reduction %" : ((model1Latency - model2Latency) / model1Latency ) *100
            })
    df_latency =  pd.DataFrame(results)
    display(df_latency)
    df_latency.to_csv(
        output_dir / "results/latency_benchmark.csv",
        index=False
    )

    return df_latency
                        
            