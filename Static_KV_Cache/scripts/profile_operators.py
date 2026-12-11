from torch.profiler import profile, ProfilerActivity
import torch
import pandas as pd
from pathlib import Path
from IPython.display import display
from v2_withCache import BigramLanguageModel
from v3_withStaticKVCache import StaticGPT
torch.manual_seed(42)

output_dir = "results"
Path(output_dir).mkdir(parents=True, exist_ok=True) 
device = "cuda" if torch.cuda.is_available() else "cpu"
m1 = BigramLanguageModel(
    use_cache=False
).to(device)

staticGpt = StaticGPT(
    use_cache=False
).to(device)
staticGpt.load_state_dict(m1.state_dict())
m1.eval()
staticGpt.eval()

vocab_size = 65

prompt_length = 255
idx = torch.randint(0, vocab_size, (1, prompt_length) , device= device)
next_idx = torch.randint(0, vocab_size, (1,1), device=device)
profilers={}
models = {
    "Dynamic" : m1,
    "Static": staticGpt 
}
for mode , model in models.items() :
    model.eval()

    with torch.no_grad() :

        for _ in range(5) :
            model.prefill(idx)
            model.decode(next_idx)
            model.set_cache(False)
        torch.cuda.synchronize()

        # prefill
        model.prefill(idx)

        # decode profiling
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA] , 
            record_shapes= True, 
            profile_memory= True) as pref:

            logits = model.decode(next_idx) 
            torch.cuda.synchronize()
        profilers[str(model)] = pref
        del logits
        model.set_cache(False)

            
results = []

for mode , prof in profilers.items() :

    events = [ e for e in prof.key_averages()
             if e.key.startswith("aten::")]
    for e in events :
        results.append({
            "Mode": mode ,
            "Operation" : e.key ,
            "Self CPU time (ms)" : e.self_cpu_time_total /1000 ,
            "Self GPU time (ms)" : e.self_device_time_total / 1000 ,
            "Self GPU Memory utilized (KiB)" : e.self_device_memory_usage /1024 ,
            "Calls" : e.count
        })

df_profiler = pd.DataFrame(results)

operators = [
    "aten::cat",
    "aten::slice",
    "aten::copy_",
    "aten::as_strided",
    "aten::arange",
    "aten::mm",
    "aten::addmm",
    "aten::bmm"
]

df_comparison = df_profiler[
    df_profiler["Operation"].isin(operators)
].pivot(
    index="Operation",
    columns="Mode",
    values=[
        "Self CPU time (ms)",
        "Self GPU time (ms)",
        "Self GPU Memory utilized (KiB)",
        "Calls"
    ]
)

display(df_comparison.round(3))

df_profiler.to_csv(
    f"{output_dir}/operator_profile_255.csv",
    index=False
)

df_export = df_comparison.copy()

df_export.columns = [
    f"{metric}_{mode}"
    for metric, mode in df_export.columns
]

df_export.reset_index().to_csv(
    f"{output_dir}/operator_comparison_255.csv",
    index=False
)