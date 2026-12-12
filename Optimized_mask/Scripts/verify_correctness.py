   
import torch
import pandas as pd
from pathlib import Path    
from IPython.display import display


def verify_correctness(staticGpt, optimized, vocab_size, device , output_dir):
    staticGpt.eval()
    optimized.eval()
    optimized.set_cache(False)
    staticGpt.set_cache(False)

    results = []
    with torch.no_grad() :
        for context in [32,64,128, 255] :
            idx = torch.randint(0,vocab_size , (1, context) , device=device)
            next_idx = torch.randint(0, vocab_size , (1,1), device= device)

            staticPrefillLogits = staticGpt.prefill(idx)
            optimizedPrefillLogits = optimized.prefill(idx)

            staticDecodeLogits = staticGpt.decode(next_idx)
            optimizedDecodeLogits = optimized.decode(next_idx)

            torch.testing.assert_close(
                staticPrefillLogits,
                optimizedPrefillLogits,
                rtol=1e-4,
                atol=1e-5
            )

            torch.testing.assert_close(
                staticDecodeLogits ,
                optimizedDecodeLogits,
                rtol=1e-4,
                atol=1e-5
            )
            results.append({
                "Context length" : context ,
                "Prefill Max error" : (optimizedPrefillLogits - staticPrefillLogits).abs().max().item() ,
                "Decode Max error" : (optimizedDecodeLogits - staticDecodeLogits).abs().max().item() ,
                "Status" :"Passed"
            })

            staticGpt.set_cache(False)
            optimized.set_cache(False)
    df_correctness = pd.DataFrame(results)
    display(df_correctness)
    df_correctness.to_csv(
            output_dir / "results/correctness.csv",
            index=False
        )
    return df_correctness



def verify_multi_token(staticGpt, optimized, vocab_size, device, output_dir):
    staticGpt.eval()
    optimized.eval()

    staticGpt.set_cache(False)
    optimized.set_cache(False)
    results = []
    with torch.no_grad():

        for T in [1, 2, 4, 8]:

            idx = torch.randint(
                0, vocab_size, (1, 32), device=device
            )

            next_idx = torch.randint(
                0, vocab_size, (1, T), device=device
            )

            staticGpt.prefill(idx)
            optimized.prefill(idx)

            static_logits = staticGpt.decode(next_idx)
            optimized_logits = optimized.decode(next_idx)

            torch.testing.assert_close(
                static_logits,
                optimized_logits,
                rtol=1e-4,
                atol=1e-5
            )

            results.append({
                "Cached Context": 32,
                "New Tokens": T,
                "Max Error": (
                    static_logits - optimized_logits
                ).abs().max().item(),
                "Status": "PASSED"
            })

            staticGpt.set_cache(False)
            optimized.set_cache(False)

    df_multi_token = pd.DataFrame(results)
    display(df_multi_token)

    df_multi_token.to_csv(
        output_dir / "results/multi_token_correctness.csv",
        index=False
    )

    return df_multi_token