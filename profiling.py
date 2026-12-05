import torch
import json
import pandas as pd
from pathlib import Path
from torch.profiler import profile, record_function, ProfilerActivity
# from gpt_language_model.model import BigramLanguageModel

output_dir = Path("results/baseline/prefill")
output_dir.mkdir(parents=True, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
prompt_length = [32,64, 128 , 256]
result = []
model = BigramLanguageModel(use_cache=False)
m = model.to(device)
m.eval()


for prompt in prompt_length:
    idx = torch.randint(0, vocab_size, (1, prompt), device=device)

    # warm-up to avoid profiling overhead
    for _ in range(5):
        logits = m.prefill(idx)
        del logits
        model.set_cache(False)

    if context.device.type =='cuda' :
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_memory = torch.cuda.memory_allocated()
    elif context.device.type == 'mps' :
        torch.mps.synchronize()
        torch.mps.reset_peak_memory_stats()
        baseline_memory = torch.mps.memory_allocated()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA] , profile_memory= True,record_shapes= True) as prof:
        logits = m.prefill(idx)
        torch.cuda.synchronize()
    peak_memory = torch.cuda.max_memory_allocated()
    allocated_memory = torch.cuda.memory_allocated()
    kv_cache_memory = 0
    for block in m.blocks:
        for head in block.sa.head:
            k = head.k_cache
            v = head.v_cache
            kv_cache_memory +=  (head.k_cache.element_size() * head.k_cache.numel()
            + head.v_cache.element_size() * head.v_cache.numel())
    events = [ e for e in prof.key_averages()
                if e.key.startswith("aten::")]

    cpu_time = sum(e.self_cpu_time_total for e in events)/1000
    # gpu_time = sum(e.self_device_time_total for e in events)/1000
    operator_events = [ e for e in events
                       if e.key.startswith("aten::")]
    gpu_time = sum(e.self_device_time_total for e in operator_events) / 1000
    result.append({
        "prompt_length": prompt,
        "cpu_time": cpu_time,
        "gpu_time": gpu_time,
        "peak_memory": peak_memory /1024**2 ,
        "Extra GPU Memory " : (peak_memory - baseline_memory)/1024**2 ,
        "Kv Cache Memory" : kv_cache_memory / 1024**2,
        "Allocated After Prefill": allocated_memory / 1024**2
    })

    print(f"Prompt Length: {prompt}")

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
    df.to_csv(
        output_dir / f"operators_{prompt}.csv",
        index=False
        )
    display(df.head(15))

df_final = pd.DataFrame(result)
df_final.to_csv(
    output_dir / "summary.csv",
    index=False
)
display(df_final)

# metadata = {
#     "gpu": torch.cuda.get_device_name(0),
#     "pytorch_version": torch.__version__,
#     "cuda_version": torch.version.cuda,
#     "dtype": str(next(m.parameters()).dtype),
#     "batch_size": 1,
#     "n_layers": len(m.blocks),
#     "n_heads": len(m.blocks[0].sa.head),
#     "parameters": sum(p.numel() for p in m.parameters()),
#     "prompt_lengths": prompt_length,
#     "kv_cache": True,
#     "warmup_iterations": 5
# }

# with open(output_dir / "metadata.json", "w") as f:
#     json.dump(metadata, f, indent=4)
