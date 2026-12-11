import torch
import pandas as pd
import time
import statistics
from v2_withCache import BigramLanguageModel
from v3_withStaticKVCache import  StaticGPT
from pathlib import Path
from IPython.display import display
output_dir = "results"
Path(output_dir).mkdir(parents=True, exist_ok=True)

vocab_size = 65
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

m1 = BigramLanguageModel(
    use_cache=False
).to(device)

staticGpt = StaticGPT(
    use_cache=False
).to(device)


m1.eval()
staticGpt.eval()
staticGpt.load_state_dict(m1.state_dict())
results = []
with torch.no_grad() :
    for context_length in [32,64,128,255] :

        idx= torch.randint(0, vocab_size, (1, context_length) , device=device)
        next_idx = torch.randint(0, vocab_size, (1, 1) , device=device)
        full_idx = torch.cat([idx, next_idx], dim=1)
        timing = {
            "uncache" :[] ,
            "dynamic" : [] ,
            "static" : []
        }

        for mode in timing :
            for i in range(0,25) :
                m1.set_cache(False)
                staticGpt.set_cache(False)
                if mode == "dynamic" :
                    m1.prefill(idx)
                elif mode == "static":
                    staticGpt.prefill(idx)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == "uncache" :
                    logits ,  _ = m1(full_idx)
                elif mode == "dynamic" :
                    logits = m1.decode(next_idx) 
                else  :
                    logits = staticGpt.decode(next_idx)
                torch.cuda.synchronize()
                elapsed = ( time.perf_counter() - start ) * 1000
                if i >= 5:
                    timing[mode].append(elapsed)
                    
                del logits
                m1.set_cache(False)
                staticGpt.set_cache(False)
        uncachedTime = statistics.median(timing["uncache"])
        dynamicTime = statistics.median(timing["dynamic"])
        staticTime = statistics.median(timing["static"])
        results.append({
            "Context Length": context_length,
            "Uncached Latency (ms)": uncachedTime,
            "Dynamic Latency (ms)": dynamicTime,
            "Static Latency (ms)": staticTime,

            "Dynamic Speedup": uncachedTime / dynamicTime,
            "Static Speedup": uncachedTime / staticTime,

            "Static vs Dynamic Speedup": dynamicTime / staticTime,

            "Latency Reduction (%)": (
                (dynamicTime - staticTime) / dynamicTime
            ) * 100
        })
df = pd.DataFrame(results)

display(df)

df.to_csv(
    f"{output_dir}/latency_benchmark.csv",
    index=False
)
                
