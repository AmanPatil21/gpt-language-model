import torch
from torch.profiler import profile, ProfilerActivity , record_function
# from gpt_language_model.model import BigramLanguageModel

# context_length = 128
context = [32, 64, 128, 255]
vocab_size = 65
device = "cuda" if torch.cuda.is_available() else "cpu"
model = BigramLanguageModel(use_cache=True)
model.to(device)
model.eval()
decode_result = []
for context_length in context:
    idx = torch.randint(0, vocab_size , (1, context_length), device= device)
    next_idx = torch.randint(0, vocab_size , (1, 1), device= device)
    # Warm-up decode
    for _ in range(5):
        logits = model.prefill(idx)
        del logits
        logits = model.decode(next_idx)
        torch.cuda.synchronize()
        del logits
        model.set_cache(False)

    logits = model.prefill(idx)
    del logits
    kv_cache_size_before_decode = 0
    for block in model.blocks:
        for head in block.sa.head:
            kv_cache_size_before_decode += (head.k_cache.element_size() * head.k_cache.numel() + head.v_cache.element_size()*head.v_cache.numel())

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline_memory = torch.cuda.memory_allocated()
    
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True , profile_memory= True) as prof : 
        logits = model.decode(next_idx)
        torch.cuda.synchronize()
    
    kv_cache_size_after_decode = 0
    for block in model.blocks:
        for head in block.sa.head:
            kv_cache_size_after_decode += (head.k_cache.element_size() * head.k_cache.numel() + head.v_cache.element_size()*head.v_cache.numel())
    
    peak_memory = torch.cuda.max_memory_allocated()
    allocated_memory = torch.cuda.memory_allocated()
    events = [ e for e in prof.key_averages()
                if e.key.startswith("aten::")]
    cpu_time = sum(e.self_cpu_time_total for e in events)/1000
    # gpu_time = sum(e.self_device_time_total for e in events)/1000
    gpu_time = sum(e.self_device_time_total for e in events) / 1000
    decode_result.append({
    "prompt_length": context_length,
    "cpu_time": cpu_time,
    "gpu_time": gpu_time,
    "peak_memory": peak_memory /1024**2 ,
    "Extra GPU Memory " : (peak_memory - baseline_memory)/1024**2 ,
    "Allocated After Prefill": allocated_memory / 1024**2 ,
    "kv cache size after decode" : kv_cache_size_after_decode / 1024**2 ,
    "kv cache size before decode": kv_cache_size_before_decode /1024**2 ,
    "KV Cache Growth (KiB)": (kv_cache_size_after_decode - kv_cache_size_before_decode) / 1024,
    })
    
    print(f"Prompt Length: {context_length}")
    
    # print(events.table(sort_by='self_cpu_time_total' , row_limit=10))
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
    for e in events])
    
    del logits
    model.set_cache(False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.float_format", "{:.3f}".format)
    df = df.sort_values(by="Self GPU (ms)" , ascending=False).reset_index(drop=True)
    # df.to_csv(
    #     output_dir / f"operators_{prompt}.csv",
    #     index=False
    #     )
    display(df.head(15))
df_final = pd.DataFrame(decode_result)
display(df_final)

df_final.to_csv(
    output_dir / "memory_summary.csv",
    index=False
)