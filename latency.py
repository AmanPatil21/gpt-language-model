import time
import statistics
import pandas as pd

latency_results = []

model.eval()

with torch.no_grad():

    for context_length in [32, 64, 128, 255]:

        idx = torch.randint(
            0, vocab_size,
            (1, context_length),
            device=device
        )

        next_idx = torch.randint(
            0, vocab_size,
            (1, 1),
            device=device
        )

        full_idx = torch.cat([idx, next_idx], dim=1)

        timings = {
            False: [],
            True: []
        }

        for use_cache in [False, True]:

            for iteration in range(25):

                model.set_cache(False)

                if use_cache:
                    logits = model.prefill(idx)
                    del logits

                torch.cuda.synchronize()

                start = time.perf_counter()

                if use_cache:
                    logits = model.decode(next_idx)
                else:
                    logits, _ = model(full_idx)

                torch.cuda.synchronize()

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                # First 5 iterations are warm-up
                if iteration >= 5:
                    timings[use_cache].append(elapsed)

                del logits
                model.set_cache(False)

        uncached = statistics.median(timings[False])
        cached = statistics.median(timings[True])

        latency_results.append({
            "Context Length": context_length,
            "Uncached Latency (ms)": uncached,
            "Cached Latency (ms)": cached,
            "Uncached Tokens/sec": 1000 / uncached,
            "Cached Tokens/sec": 1000 / cached,
            "Speedup": uncached / cached
        })

df_latency = pd.DataFrame(latency_results)

display(df_latency.round(3))
df_latency.to_csv(
    output_dir / "latency_benchmark.csv",
    index=False
)