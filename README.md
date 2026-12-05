# Qwen4-35B-A3B GGUF Benchmarks (`llama.cpp` + MoE Cache)

Reproducible speed and isolated coding benchmarks comparing **`UD-Q4_K_XL`**, **`Q6_K`**, and **`Q8_0`** quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a 32 GB GPU using `llama.cpp` router mode, GPU MoE expert caching (`--cpu-moe` + `--moe-cache-mib`), lazy-loaded PLE n-gram embeddings (`--lazy-mode on -ot per_layer_token_embd=CPU`), and MTP speculative decoding (`--spec-type draft-mtp`).

## Hardware & Runtime

- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM)
- **CPU / RAM:** AMD Ryzen 9 9950X3D · 64 GB DDR5-6000 (EXPO)
- **Runtime:** `llama.cpp` `b12970` (CUDA 13, native `sm_120`)
- **Context / Multimodal:** `131,072` tokens (`q8_0` KV cache) + `mmproj-BF16` + MTP draft head (`--spec-draft-n-max 2`)

## Results

### Speed (Prefill & Decode with Warm MoE Cache)

![Speed comparison](charts/speed_comparison.svg)

| Quant | MoE Placement | VRAM Used | Prefill (5.5K tok) | Decode (Warm) | Decode (Cold) |
|---|---|---:|---:|---:|---:|
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 100% VRAM | 29.3 / 32.6 GB | **9,754 t/s** | **252.1 t/s** | 221.1 t/s |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q6_K` | `cpu-moe` + 20 GB GPU cache | 30.3 / 32.6 GB | 3,898 t/s | **208.9 t/s** | 84.9 t/s |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` | `cpu-moe` + 20 GB GPU cache | 30.6 / 32.6 GB | 2,128 t/s | **132.8 t/s** | 67.5 t/s |

### Isolated Coding Quality (32 Executable Unit Tests)

Each model is freshly unloaded and reloaded in isolation (`cache_prompt: false`, `seed: 42`, `max_tokens: 16384`, zero shared context) across three non-trivial Python tasks:
1. **`intervals` (10 tests):** O(N log N) sweep-line priority interval scheduler with tie-breaking, segment merging, and a 20,000-interval performance test.
2. **`expr_eval` (14 tests):** Recursive-descent expression evaluator (no `eval`/`exec`/`ast`) with right-associative `**`, `-2**2 == -4`, short-circuit ternary `?:`, and lexical `let ... in ...` shadowing.
3. **`async_pool` (8 tests):** `asyncio` bounded-concurrency task executor with order preservation, retries, per-attempt timeout cancellation, and slot release during `retry_delay`.

![Isolated coding benchmark](charts/coding_benchmark.svg)

| Quant | `intervals` | `expr_eval` | `async_pool` | Total | Avg Decode |
|---|---:|---:|---:|---:|---:|
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` | **10 / 10** | **14 / 14** | **8 / 8** | **32 / 32 (100%)** | 128 t/s |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q6_K` | **10 / 10** | 0 / 14 *(hit 16k cap)* | **8 / 8** | 18 / 32 (56%) | 167 t/s |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 2 / 10 *(`NameError`)* | 0 / 14 *(hit 16k cap)* | **8 / 8** | 10 / 32 (31%) | 226 t/s |

### Base `Q8_0` vs Uncensored `Q8_0` (Abliteration Impact)

Head-to-head comparison of [`ggml-org/Qwen4-35B-A3B-GGUF:Q8_0`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (49.0 GB, `IQ4_NL` engram) against [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (60.0 GB, `Q8_0` engram) under identical router tuning (`--models-max 1`, `cpu-moe`, `20 GB` GPU cache, `batch-size 8192`, `ubatch-size 2048`, MTP `n-max 2`, `131K` `q8_0` KV cache).

![Base Q8_0 vs Uncensored Q8_0](charts/q8_vs_uncensored.svg)

| Model | Load | Warm Decode | MTP | Prefill (5.5K) | Coding Score | Total Tokens | Total Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | **10.8s** | **147.9 t/s** | 63.0% | **1,415 t/s** | **32 / 32 (100%)** | **24,017** | **192.8s** |
| `AtomicChat Q8_0` (Uncensored) | 13.5s | 145.8 t/s | **66.1%** | 1,413 t/s | **32 / 32 (100%)** | 30,853 (+28.5%) | 237.8s (+23.3%) |

*Note: `expr_eval` was re-run with `max_tokens: 20480` after upgrading the anti-`eval`/`ast` check in `bench_coding.py` from regex matching to Python `ast.parse` so comments and docstrings do not trigger false positives.*

### Key Takeaways

- **Dynamic GPU MoE Cache (`--cpu-moe --moe-cache-mib 20480`) beats static layer splitting (`-ncmoe`):** on `Q8_0`, switching from static `-ncmoe 20` + 3.5 GB cache (`52 t/s`) to full `--cpu-moe` + 20 GB cache jumped sustained decode to **132.8–147.9 t/s** (2.5× faster), while keeping full 8-bit weights usable on a 32 GB GPU.
- **Quantization shows up on long-horizon coding:** on `expr_eval`, only `Q8_0` cleanly terminated its reasoning (14,212 tokens, 367-line parser, 14/14 passing on the first try), while `Q6_K` and `UD-Q4_K_XL` overthought past 16,384 tokens, and `UD-Q4_K_XL` introduced a variable typo (`pop_`) on `intervals`.
- **Abliteration did not hurt coding accuracy:** `AtomicChat Q8_0 Uncensored` matched the base `Q8_0` model at **32 / 32 (100%)** with virtually identical tok/s (`145.8` vs `147.9 t/s`). Its main trade-off is **+28.5% more verbose reasoning** (most visible on `async_pool`: 9,114 vs 5,089 tokens), making wall-clock completion ~23% slower.

## Usage

Requires Python 3.10+ (stdlib only — no `pip install` needed) and a running `llama serve` router instance (see [`models.user.ini.example`](models.user.ini.example)).

```bash
# 1. Start llama.cpp router
llama serve --host 127.0.0.1 --port 9931 --models-preset models.user.ini

# 2. Run speed benchmark
python3 bench_speed.py \
  --base-url http://127.0.0.1:9931 \
  --models \
    ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 \
    ggml-org/Qwen4-35B-A3B-GGUF:Q6_K \
    unsloth/Qwen4-35B-A3B-GGUF:Q4_K_XL \
  --out results/speed_results.json

# 3. Run isolated 32-test coding benchmark
python3 bench_coding.py \
  --base-url http://127.0.0.1:9931 \
  --models \
    ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 \
    ggml-org/Qwen4-35B-A3B-GGUF:Q6_K \
    unsloth/Qwen4-35B-A3B-GGUF:Q4_K_XL \
  --out results/coding_results.json

# 4. Regenerate SVG charts
python3 render_charts.py \
  --speed results/speed_results.json \
  --coding results/coding_results.json \
  --out-dir charts
```

## License

MIT
