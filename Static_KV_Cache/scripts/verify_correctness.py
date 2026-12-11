import pandas as pd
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

results = []

for prompt_length in [32,64,128,255] :

    idx = torch.randint(0, vocab_size ,(1, prompt_length) , device=device )
    next_idx = torch.randint(0,vocab_size, (1,1) , device= device)

    full_idx = torch.cat([idx, next_idx] , dim=1)
    #uncached 
    m1.set_cache(False)
    Uncache_logits , _ = m1(full_idx)

    # cached dynamic 
    m1.prefill(idx)
    dynamic_logits = m1.decode(next_idx)

    # static cache 
    staticGpt.prefill(idx)
    static_logits = staticGpt.decode(next_idx)

    uncachedT = Uncache_logits[:, -1,:]
    dynamicT = dynamic_logits[:,-1,:]
    staticT  = static_logits[:,-1 ,:]

    torch.testing.assert_close(uncachedT, dynamicT , rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(dynamicT, staticT, rtol=1e-4, atol=1e-5)

    results.append({
         "Context Length": prompt_length,
            "Uncached vs Dynamic": (
                uncachedT - dynamicT
            ).abs().max().item(),

            "Uncached vs Static": (
                uncachedT - staticT
            ).abs().max().item(),

            "Dynamic vs Static": (
                dynamicT - staticT
            ).abs().max().item(),

            "Status": "PASSED"
    })

    m1.set_cache(False)
    staticGpt.set_cache(False)

df = pd.DataFrame(results)

display(df)
df.to_csv(
    f"{output_dir}/correctness.csv",
    index=False
)