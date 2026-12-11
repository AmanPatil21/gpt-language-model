import torch 
import pandas as pd
from pathlib import Path
from torch.profiler import profile, ProfilerActivity , record_function
from v2_withCache import BigramLanguageModel
from IPython.display import display

output_dir = Path("results/baseline/decoding")
output_dir.mkdir(parents=True , exist_ok=True)
context_length = [32,64, 128, 255]
vocab_size = 65
device = 'cuda'  if torch.cuda.is_available() else 'cpu'
model = BigramLanguageModel(use_cache=False)
model.to(device)
model.eval()


model.set_cache(False)
summary_results=[]

for prompt_length in context_length: 
    idx = torch.randint(0, vocab_size, (1, prompt_length), device= device)
    next_idx = torch.randint(0, vocab_size , (1, 1) , device = device)
    full_idx = torch.cat([idx, next_idx] , dim=1)
    with torch.no_grad():
        model.set_cache(False)
        for i in range(5):
            logits, _ = model(full_idx)
            del logits
    for _ in range(5):
        model.set_cache(False)
        logits = model.prefill(idx)
        del logits
        logits = model.decode(next_idx)
        del logits
        model.set_cache(False)
    torch.cuda.synchronize()
    with torch.no_grad() :
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory = True) as prof :
            logits, _ = model(full_idx)
            torch.cuda.synchronize()
    
    
    model.set_cache(False)
    logits = model.prefill(idx)
    del logits
    
    torch.cuda.synchronize()
    
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA] , record_shapes= True, profile_memory= True)  as profKV :
        logits= model.decode(next_idx)
        torch.cuda.synchronize()
    
    with torch.no_grad():
        # Without cache
        model.set_cache(False)
        full_idx = torch.cat([idx, next_idx], dim=1)
        logits_no_cache, _ = model(full_idx)
        # With cache
        model.prefill(idx)
        logits_cache = model.decode(next_idx)
        torch.testing.assert_close(
            logits_no_cache[:, -1, :],
            logits_cache[:, -1, :],
            rtol=1e-4,
            atol=1e-5
        )
        max_error = (logits_no_cache[:, -1, :] - logits_cache[:, -1, :]).abs().max().item()
        print(f"Context: {prompt_length} | "f"Max error: {max_error:.8f} | PASSED")
        del logits_no_cache, logits_cache
        model.set_cache(False)
    events_no_kv = [e for e in prof.key_averages()
                    if e.key.startswith("aten::")]
    
    events_kv = [e for e in profKV.key_averages()
                if e.key.startswith("aten::")]
    df = pd.DataFrame([{
        "Operation": e.key,
        "CPU Total (ms)": e.cpu_time_total / 1000,
        "Self CPU (ms)": e.self_cpu_time_total / 1000,
        "GPU Total (ms)": e.device_time_total / 1000,
        "Self GPU (ms)": e.self_device_time_total / 1000,
        "CPU Memory (KB)": e.cpu_memory_usage / 1024,
        "Self CPU Memory (KB)": e.self_cpu_memory_usage / 1024,
        "GPU Memory (KB)": e.device_memory_usage / 1024,
        "Self GPU Memory (KB)": e.self_device_memory_usage / 1024,
        "Calls": e.count
        }
        for e in events_no_kv])
    dfkv = pd.DataFrame([{
        "Operation": e.key,
        "CPU Total (ms)": e.cpu_time_total / 1000,
        "Self CPU (ms)": e.self_cpu_time_total / 1000,
        "GPU Total (ms)": e.device_time_total / 1000,
        "Self GPU (ms)": e.self_device_time_total / 1000,
        "CPU Memory (KB)": e.cpu_memory_usage / 1024,
        "Self CPU Memory (KB)": e.self_cpu_memory_usage / 1024,
        "GPU Memory (KB)": e.device_memory_usage / 1024,
        "Self GPU Memory (KB)": e.self_device_memory_usage / 1024,
        "Calls": e.count
        }
        for e in events_kv])
    del logits
    model.set_cache(False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.float_format", "{:.3f}".format)
    df = df.sort_values(by="Self GPU (ms)" , ascending=False).reset_index(drop=True)
    dfkv = dfkv.sort_values(by="Self GPU (ms)", ascending=False).reset_index(drop=True)
    # df.to_csv(
    #     output_dir / f"operators_{prompt}.csv",
    #     index=False
    #     )
    print(f"{prompt_length}")
    display(df.head(15))
    display(dfkv.head(15))
    
    summary_results.append({
        "Context Length": prompt_length,
        "Uncached CPU (ms)": df["Self CPU (ms)"].sum(),
        "Cached CPU (ms)": dfkv["Self CPU (ms)"].sum(),
        "Uncached GPU (ms)": df["Self GPU (ms)"].sum(),
        "Cached GPU (ms)": dfkv["Self GPU (ms)"].sum(),
        "GPU Activity Speedup": (df["Self GPU (ms)"].sum()/ dfkv["Self GPU (ms)"].sum()),
        "Uncached ATen Calls": df["Calls"].sum(),
        "Cached ATen Calls": dfkv["Calls"].sum(),
        "Maximum Logit Error": max_error
    })

    # with pd.ExcelWriter(output_dir / f"operators_{prompt_length}.xlsx",) as writer:
    #     df.to_excel(writer, sheet_name="df1", index=False)
    #     dfkv.to_excel(writer, sheet_name="df2", index=False)

df_summary = pd.DataFrame(summary_results)
display(
    df_summary.style.format({
        "Maximum Logit Error": "{:.3e}"
    })
)
df_summary.to_csv(output_dir/"profiling_summary.csv", index= False)