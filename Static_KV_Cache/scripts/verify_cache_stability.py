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
idx = torch.randint(0, vocab_size, (1, 32) , device= device)

staticGpt.prefill(idx)

head = staticGpt.blocks[0].sa.head[0]

k_ptr_before = head.k_cache.data_ptr()
v_ptr_before = head.v_cache.data_ptr()

for i in range(0,5):
    next_idx = torch.randint(0, vocab_size, (1,1), device= device)

    staticGpt.decode(next_idx)

    assert head.k_cache.data_ptr() == k_ptr_before
    assert head.v_cache.data_ptr() == v_ptr_before

    assert head.cache_position == 32 + i + 1

    print(
        f"Step: {i + 1} | "
        f"Position: {head.cache_position} | "
        f"K address: {head.k_cache.data_ptr()} | "
        f"V address: {head.v_cache.data_ptr()}"
    )
print(f"{staticGpt.blocks[0].sa.head[0].cache_position}")
staticGpt.set_cache(False)