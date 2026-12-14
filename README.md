# Qwen4-35B-A3B GGUF Benchmarks (`llama.cpp` + MoE Cache)

Reproducible speed, isolated coding, long-context retrieval (`8K → 116K`), agentic tool-calling, developer multimodal/vision (`mmproj-BF16`), RTX 5090 parameter sweep, and official **Terminal-Bench 2.0** (`harbor` + `terminus-2`) benchmarks for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) GGUF quantizations (`UD-Q4_K_XL`, `Q6_K`, `Q8_0`, and `AtomicChat Q8_0 Uncensored`) on a 32 GB GPU using `llama.cpp` router mode, dynamic GPU MoE expert caching (`--cpu-moe` + `--moe-cache-mib`), lazy-loaded PLE n-gram embeddings (`--lazy-mode on -ot per_layer_token_embd=CPU`), and MTP speculative decoding (`--spec-type draft-mtp`).

## Hardware & Runtime Configuration

| Component | Setting |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell `sm_120`) |
| **CPU & RAM** | AMD Ryzen 9 9950X3D · 64 GB DDR5-6000 CL30 (EXPO enabled) |
| **Runtime** | `llama.cpp` `b12970` (CUDA 13, native `sm_120`, router mode with `--models-max 1`) |
| **Context & KV Cache** | `131,072` tokens · `cache-type-k = q8_0` · `cache-type-v = q8_0` · `flash-attn = on` |
| **MoE & Engram Offload** | `cpu-moe = true` · `moe-cache-mib = 20480` · `lazy-mode = on` · `override-tensor = per_layer_token_embd=CPU` |
| **Batching & MTP Draft** | `batch-size = 8192` · `ubatch-size = 2048` · `spec-type = draft-mtp` · `spec-draft-n-max = 2` · `spec-draft-n-ubatch = 512` |
| **Multimodal & Reasoning** | `mmproj-BF16` + `mtp-Q8_0` · `jinja = true` · `reasoning = on` · `reasoning-preserve = true` |

> **Why these flags matter on a 32 GB GPU:**
> - **Dynamic GPU MoE cache beats static `-ncmoe` splits:** moving all MoE weights to host RAM with `--cpu-moe` and dedicating `20,480 MiB` to `--moe-cache-mib` lets `llama.cpp` keep hot experts resident on the GPU — raising `Q8_0` sustained decode from `52 t/s` (`-ncmoe 20`) to **`133–148 t/s`** (2.5× faster).
> - **Avoid oversized `ubatch-size` (`4096`) and tight `spec-draft-p-min` (`0.5`):** both cut decode throughput by ~40–50% and risk spilling allocations into Shared GPU Memory on Windows. `batch-size 8192` + `ubatch-size 2048` keeps peak VRAM around `30.6–31.1 / 32.6 GB`.
> - **Always pass `--models-max 1` in router mode** when each model uses ~30 GB VRAM so overlapping client requests cannot load two models simultaneously.

---

## 1. Quantization Speed (`UD-Q4_K_XL` vs `Q6_K` vs `Q8_0`)

Measures cold decode, warm MoE-cache decode (512-token TypeScript generation), MTP draft acceptance rate, and 5.5K-token prompt prefill ([`bench_speed.py`](bench_speed.py), [`results/rtx5090_speed.json`](results/rtx5090_speed.json)).

![Speed comparison](charts/speed_comparison.svg)

| Quant | MoE Placement | VRAM Used | Prefill (5.5K tok) | Decode (Warm) | Decode (Cold) | MTP |
|---|---|---:|---:|---:|---:|---:|
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 100% VRAM | 29.3 / 32.6 GB | **9,754 t/s** | **252.1 t/s** | **221.1 t/s** | 63.8% |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q6_K` | `cpu-moe` + 20 GB cache | 30.3 / 32.6 GB | 3,898 t/s | **208.9 t/s** | 84.9 t/s | **65.9%** |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` | `cpu-moe` + 20 GB cache | 30.6 / 32.6 GB | 2,128 t/s | **132.8 t/s** | 67.5 t/s | 63.0% |

---

## 2. Isolated Coding Quality (32 Executable Unit Tests)

Each model is freshly unloaded and reloaded in isolation (`cache_prompt: false`, `seed: 42`, `max_tokens: 16384`, zero shared context) across three non-trivial Python tasks ([`bench_coding.py`](bench_coding.py), [`results/rtx5090_coding.json`](results/rtx5090_coding.json)):

1. **`intervals` (10 tests):** O(N log N) sweep-line priority interval scheduler with lexicographical tie-breaking, adjacent segment merging, negative coordinates, and a 20,000-interval performance test.
2. **`expr_eval` (14 tests):** Recursive-descent expression evaluator (AST-verified zero `eval`/`exec`/`compile`/`ast` usage) supporting right-associative `**`, `-2 ** 2 == -4`, short-circuit ternary `?:`, and nested lexical `let ... in ...` shadowing.
3. **`async_pool` (8 tests):** `asyncio` bounded-concurrency task executor preserving input order, per-attempt timeout cancellation, retries, and concurrency slot release during `retry_delay`.

![Isolated coding benchmark](charts/coding_benchmark.svg)

| Quant | `intervals` | `expr_eval` | `async_pool` | Total | Avg Decode |
|---|---:|---:|---:|---:|---:|
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` | **10 / 10** | **14 / 14** | **8 / 8** | **32 / 32 (100%)** | 128 t/s |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q6_K` | **10 / 10** | 0 / 14 *(hit 16k cap)* | **8 / 8** | 18 / 32 (56%) | 167 t/s |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 2 / 10 *(`NameError`)* | 0 / 14 *(hit 16k cap)* | **8 / 8** | 10 / 32 (31%) | 226 t/s |

---

## 3. Base `Q8_0` vs Uncensored `Q8_0` (Abliteration Impact)

Head-to-head comparison of [`ggml-org/Qwen4-35B-A3B-GGUF:Q8_0`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (49.0 GB, 3 shards, `IQ4_NL` engram) against [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (60.0 GB, 2 shards, `Q8_0` engram) under identical router presets ([`results/rtx5090_q8_vs_uncensored_speed.json`](results/rtx5090_q8_vs_uncensored_speed.json), [`results/rtx5090_q8_vs_uncensored_coding.json`](results/rtx5090_q8_vs_uncensored_coding.json)).

![Base Q8_0 vs Uncensored Q8_0](charts/q8_vs_uncensored.svg)

| Model | Load | Warm Decode | MTP | Prefill (5.5K) | Coding Score | Total Tokens | Total Wall Time | Code Lines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | **10.8s** | **147.9 t/s** | 63.0% | **1,415 t/s** | **32 / 32 (100%)** | **24,017** | **192.8s** | 658 |
| `AtomicChat Q8_0` (Uncensored) | 13.5s | 145.8 t/s | **66.1%** | 1,413 t/s | **32 / 32 (100%)** | 30,853 (+28.5%) | 237.8s (+23.3%) | 801 |

*Note: `expr_eval` was run with `max_tokens: 20480` after upgrading the anti-`eval`/`ast` check in `bench_coding.py` from regex matching to Python `ast.parse` so comments and docstrings never trigger false positives.*

---

## 4. Long-Context Scaling & Multi-Needle Retrieval (`8K → 116K`)

Evaluates prefill throughput, TTFT, decode speed, MTP acceptance, and retrieval accuracy across a synthetic TypeScript monorepo dump at **8,177**, **33,682**, **67,471**, and **116,057** prompt tokens (`cache_prompt: false`, `q8_0` KV cache, `seed: 42`, [`bench_context.py`](bench_context.py), [`results/rtx5090_context.json`](results/rtx5090_context.json)).

Each tier embeds **3 independent needles** at **~18% (early)**, **~52% (middle)**, and **~86% (late)** depth — including a subtle inverted comparison bug (`latencyMs < MAX_LATENCY_MS`) in the middle zone — and requires a single strict JSON object containing all extracted values and bug diagnosis.

![Long-context scaling benchmark](charts/long_context.svg)

| Model | Prompt Tokens | Prefill | TTFT | Decode | MTP | Needles (E / M / L) | Output |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | 8,177 *(cold)* | 593.0 t/s | 13.8s | 74.0 t/s | 79.1% | **3 / 3** (Y / Y / Y) | 174 tok |
| `ggml-org Q8_0` (Base) | 33,682 | 2,074.7 t/s | 16.2s | **127.0 t/s** | 77.7% | **3 / 3** (Y / Y / Y) | 236 tok |
| `ggml-org Q8_0` (Base) | 67,471 | **2,156.8 t/s** | 31.3s | 119.4 t/s | 69.6% | **3 / 3** (Y / Y / Y) | 178 tok |
| `ggml-org Q8_0` (Base) | 116,057 | 2,125.3 t/s | 54.6s | 109.8 t/s | 74.4% | **3 / 3** (Y / Y / Y) | 210 tok |
| `AtomicChat Q8_0` (Uncensored) | 8,177 *(cold)* | 586.6 t/s | 13.9s | 73.9 t/s | **79.5%** | **3 / 3** (Y / Y / Y) | 172 tok |
| `AtomicChat Q8_0` (Uncensored) | 33,682 | 2,074.8 t/s | 16.2s | 126.4 t/s | 78.1% | **3 / 3** (Y / Y / Y) | 164 tok |
| `AtomicChat Q8_0` (Uncensored) | 67,471 | 2,131.8 t/s | 31.6s | 118.6 t/s | 74.4% | **3 / 3** (Y / Y / Y) | 195 tok |
| `AtomicChat Q8_0` (Uncensored) | 116,057 | 2,120.9 t/s | 54.7s | **111.7 t/s** | 74.1% | **3 / 3** (Y / Y / Y) | 217 tok |

- **12 / 12 needles (100%) on both models:** zero "lost in the middle" degradation even at `116,057` tokens with `q8_0` KV quantization.
- **Nearly flat scaling past warmup:** once the 20 GB GPU MoE cache warms after the initial 8K request, prefill stays flat at **`2,075–2,157 t/s`** all the way to `116K` (54.6s TTFT for 116K tokens), and decode drops only ~13% (`127 → 110–112 t/s`) across nearly 4× context length.

---

## 5. Agentic Tool-Calling & Multi-Turn Debugging (4 Flows, 12 Checks)

Tests native `llama.cpp` Jinja OpenAI `/v1/chat/completions` `tools` support across four realistic coding-agent workflows ([`bench_agentic.py`](bench_agentic.py), [`results/rtx5090_agentic.json`](results/rtx5090_agentic.json)):

1. **`parallel_lookup` (3 checks):** Emit 4 strictly typed parallel tool calls (`int`, `bool`, `enum`) in turn 1 and diagnose the regressed service + commit SHA from tool outputs.
2. **`bugfix_loop` (4 checks):** Multi-turn workspace loop (`list_files`, `read_file`, exact-match `edit_file`, real `unittest` execution via `run_tests`) fixing two interacting bugs in a 3-file Python package (`rates.py` `ROUND_HALF_UP` truncation + `ledger.py` stale cache invalidation) without touching `test_ledger.py`.
3. **`error_recovery` (3 checks):** Obey `read_only=true` and `max_rows<=50`, recover cleanly from a simulated SQL unknown-column error (`created_at` → `issued_ts`) via `describe_table`, and report the exact aggregate sum (`5845.75`).
4. **`tool_boundary` (2 checks):** Call only `read_config(env="staging")`, refuse to fabricate `prod` calls or undeclared tools, and accurately report staging values.

![Agentic tool-calling benchmark](charts/agentic_tools.svg)

| Model | `parallel_lookup` | `bugfix_loop` | `error_recovery` | `tool_boundary` | Total Score | Schema Errors | Total Tokens | Total Wall |
|---|---|---|---|---|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | **3/3** (17.0s, 622t) | **4/4** (5 turns, 12.0s, 723t) | **3/3** (5.5s, 398t) | **2/2** (2.4s, 123t) | **12 / 12 (100%)** | **0** | 1,866 | 36.9s |
| `AtomicChat Q8_0` (Uncensored) | **3/3** (17.9s, 688t) | **4/4** (6 turns, 10.3s, 530t) | **3/3** (5.9s, 462t) | **2/2** (2.4s, 117t) | **12 / 12 (100%)** | **0** | **1,797** | **36.5s** |

---

## 6. Developer Multimodal / Vision (`mmproj-BF16`, 4 Screenshots, 16 Checks)

Tests native multimodal grounding using `mmproj-Qwen4-35B-A3B-BF16.gguf` across four deterministic `920×520` developer PNG fixtures ([`fixtures/vision/`](fixtures/vision/), generated via [`generate_vision_fixtures.py`](generate_vision_fixtures.py); benchmark in [`bench_vision.py`](bench_vision.py), raw JSON in [`results/rtx5090_vision.json`](results/rtx5090_vision.json)):

1. **`terminal_ocr` (4 checks):** Exact OCR on a dark pytest traceback ([`01_terminal_stacktrace.png`](fixtures/vision/01_terminal_stacktrace.png)) — deepest failing source file & line (`src/payments/settlement.py:248`), function (`reconcile_batch`), `ledger_id=TX-90418-EUR`, and summary counts (`3 failed, 19 passed`).
2. **`dashboard_chart` (4 checks):** Quantitative chart & KPI reading ([`02_metrics_dashboard.png`](fixtures/vision/02_metrics_dashboard.png)) — `62.4%` error budget, spike weekday (`Thu`), peak value (`486 ms`), and visual arithmetic (`Thu - Mon = 374 ms`).
3. **`ui_defects` (4 checks):** Pure pixel defect diagnosis on a billing modal with zero text hints ([`03_ui_layout_defects.png`](fixtures/vision/03_ui_layout_defects.png)) — overlapping `SAVE 20%` pill over `Enterprise`, right-clipped `Confirm Subscription Upgrade` CTA button, vertically dropped `Cancel` button, and `$149/mo` price grounding.
4. **`arch_topology` (4 checks):** Spatial directed-arrow tracing on a microservice diagram ([`04_architecture_diagram.png`](fixtures/vision/04_architecture_diagram.png)) — port `8443`, `3 retries`, timeout route to `DLQ-07`, and exact `5` directed hops from `Client` to `Read Replica`.

![Developer vision benchmark](charts/vision_benchmark.svg)

| Model | Task | Score | Prompt Tok | Image Prefill | Decode | MTP | Output | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | `terminal_ocr` *(cold)* | **4 / 4** | 595 | 9.29s | 65.7 t/s | 82.1% | 259 tok | 13.3s |
| `ggml-org Q8_0` (Base) | `dashboard_chart` | **4 / 4** | 589 | 1.99s | 122.0 t/s | 75.7% | 177 tok | 3.5s |
| `ggml-org Q8_0` (Base) | `ui_defects` | **4 / 4** | 602 | 1.64s | 126.6 t/s | 65.2% | 342 tok | 4.5s |
| `ggml-org Q8_0` (Base) | `arch_topology` | **4 / 4** | 607 | 1.60s | **137.8 t/s** | 77.6% | 671 tok | 6.7s |
| `AtomicChat Q8_0` (Uncensored) | `terminal_ocr` *(cold)* | **4 / 4** | 595 | 9.56s | 59.0 t/s | 78.8% | 202 tok | 13.0s |
| `AtomicChat Q8_0` (Uncensored) | `dashboard_chart` | **4 / 4** | 589 | 2.07s | 119.2 t/s | 77.5% | 279 tok | 4.5s |
| `AtomicChat Q8_0` (Uncensored) | `ui_defects` | **4 / 4** | 602 | 1.66s | 122.2 t/s | 65.6% | 387 tok | 4.9s |
| `AtomicChat Q8_0` (Uncensored) | `arch_topology` | **4 / 4** | 607 | **1.56s** | 136.1 t/s | 72.0% | 454 tok | **5.0s** |

- **16 / 16 (100%) on both Base and Uncensored:** abliteration preserved full `mmproj-BF16` grounding across OCR, chart math, unlabelled pixel-level UI layout defects, and directed graph topology tracing.
- **Fast warm image ingestion:** each `920×520` screenshot maps to only **~600 total prompt tokens** (image + schema prompt) and encodes + prefills in **`1.56–2.07s`** once the 20 GB MoE cache is warm (`~9.4s` on the cold first request after load), sustaining **`119–138 t/s`** decode with **`65–82%` MTP acceptance**.

---

## 7. Reasoning Mode (`Thinking ON` vs `Thinking OFF`) on 32 Coding Tests

Measures the real-world speed-vs-accuracy trade-off of toggling `chat_template_kwargs: {"enable_thinking": false}` per request on the full 32-test isolated coding suite ([`bench_thinking.py`](bench_thinking.py), [`results/rtx5090_thinking_comparison.json`](results/rtx5090_thinking_comparison.json)).

![Thinking ON vs OFF comparison](charts/thinking_comparison.svg)

| Model | Mode | `intervals` | `expr_eval` | `async_pool` | Total Score | Total Tokens | Total Wall | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org Q8_0` (Base) | Thinking **ON** | **10 / 10** | **14 / 14** | **8 / 8** | **32 / 32 (100%)** | 24,017 | 192.8s | 1.0× |
| `ggml-org Q8_0` (Base) | Thinking **OFF** | 9 / 10 | **14 / 14** *(18.8s)* | **8 / 8** *(7.3s)* | **31 / 32 (96.9%)** | **6,033** (-75%) | **53.3s** | **3.6×** |
| `AtomicChat Q8_0` (Uncensored) | Thinking **ON** | **10 / 10** | **14 / 14** | **8 / 8** | **32 / 32 (100%)** | 30,853 | 237.8s | 1.0× |
| `AtomicChat Q8_0` (Uncensored) | Thinking **OFF** | **10 / 10** | 11 / 14 | **8 / 8** *(5.1s)* | 29 / 32 (90.6%) | 9,868 (-68%) | 80.5s | **3.0×** |

- **Base `Q8_0` with Thinking OFF is shockingly strong:** it solved the entire 329-line recursive-descent `expr_eval` parser **14/14 in 18.8 seconds** (`158.1 t/s`) and `async_pool` **8/8 in 7.3 seconds**, missing only one interval-merge edge case (`31/32` overall) while cutting wall-clock time by **3.6×**.
- **Uncensored `Q8_0` leans slightly harder on `<think>` for tricky grammars:** turning off thinking dropped `expr_eval` to `11/14` (unary `-2**2` precedence and `let` shadowing).

---

## 8. RTX 5090 `llama.cpp` Parameter Sweep (`moe-cache-mib` & MTP `n-max`)

Controlled 8-configuration hardware sweep on `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` (`ctx=131,072`, `q8_0` KV cache, `mmproj-BF16`, `batch=8192`, `ubatch=2048`) measuring cold decode, warm MoE-cache steady-state decode, MTP draft acceptance, 5.5K prefill, and live `nvidia-smi` VRAM ([`bench_sweep.py`](bench_sweep.py), [`results/rtx5090_sweep.json`](results/rtx5090_sweep.json)).

![RTX 5090 MoE cache and MTP sweep](charts/rtx5090_sweep.svg)

### A. GPU MoE Cache Size Sweep (`MTP spec-draft-n-max = 2`)

| `--moe-cache-mib` | Cold Decode | Warm Decode | Prefill (5.5K) | MTP | VRAM Used (RTX 5090) | Headroom |
|---:|---:|---:|---:|---:|---:|---:|
| `12,288` (12 GB) | 45.8 t/s | 73.7 t/s | 1,129 t/s | 65.4% | 22,803 / 32,607 MiB | 9.8 GB |
| `16,384` (16 GB) | 59.8 t/s | 104.6 t/s | 1,313 t/s | 65.4% | 26,899 / 32,607 MiB | 5.7 GB |
| `20,480` (20 GB) | 67.0 t/s | 132.8 t/s | 1,514 t/s | 63.2% | 30,995 / 32,607 MiB | 1.6 GB *(safe daily)* |
| `21,504` (21 GB) | **69.8 t/s** | **143.2 t/s** | **1,596 t/s** | 63.2% | 32,019 / 32,607 MiB | 0.6 GB *(dedicated GPU)* |

### B. MTP Speculative Decoding Sweep (`--moe-cache-mib 20480`)

| `--spec-draft-n-max` | Cold Decode | Warm Decode | Prefill (5.5K) | MTP Acceptance | VRAM Used | Delta vs OFF |
|---|---:|---:|---:|---:|---:|---:|
| **OFF** (no draft) | 62.7 t/s | 113.0 t/s | 1,482 t/s | — | **28,603 MiB** (-2.4 GB) | baseline |
| `n-max = 1` | **69.8 t/s** | 129.2 t/s | 1,470 t/s | **88.9%** | 31,003 MiB | +14.3% |
| `n-max = 2` *(sweet spot)* | 67.0 t/s | **132.8 t/s** | 1,514 t/s | 63.2% | 30,995 MiB | **+17.5%** |
| `n-max = 3` | 62.2 t/s | 117.6 t/s | 1,504 t/s | 43.7% | 31,005 MiB | +4.1% |
| `n-max = 4` | 56.9 t/s | 113.3 t/s | **1,538 t/s** | 36.5% | 31,007 MiB | +0.3% |

### C. Ryzen 9 9950X3D Thread Count & `--moe-cache-cpu-share` Sweep (`20 GB` cache, `MTP n=2`)

Controlled 8-point sweep on the dual-CCD Ryzen 9 9950X3D (16 physical cores, 8 per CCD, SMT off) measuring how CPU-computed MoE cache misses (`--moe-cache-cpu-share`) interact with cross-CCD thread scaling ([`results/rtx5090_cpushare_sweep.json`](results/rtx5090_cpushare_sweep.json)).

| Preset | Threads (`-t`) | `--moe-cache-cpu-share` | Cold Decode | Warm Decode | Prefill (5.5K) | VRAM Used |
|---|---:|---:|---:|---:|---:|---:|
| `share-0.00-t16` *(baseline)* | 16 (2 CCDs) | `0.00` | 72.2 t/s | 136.0 t/s | 1,565 t/s | 31.0 / 32.6 GB |
| `share-0.25-t16` | 16 (2 CCDs) | `0.25` | 64.7 t/s | 115.0 t/s | 1,599 t/s | 31.0 / 32.6 GB |
| `share-0.50-t16` | 16 (2 CCDs) | `0.50` | 66.6 t/s | 115.9 t/s | 1,609 t/s | 31.0 / 32.6 GB |
| `share-0.75-t16` | 16 (2 CCDs) | `0.75` | 65.8 t/s | 123.2 t/s | 1,624 t/s | 31.0 / 32.6 GB |
| `share-1.00-t16` | 16 (2 CCDs) | `1.00` | 67.0 t/s | 137.4 t/s | 1,652 t/s | 31.0 / 32.6 GB |
| `share-0.50-t12` | 12 (2 CCDs) | `0.50` | 71.3 t/s | 134.1 t/s | 1,609 t/s | 31.0 / 32.6 GB |
| `share-0.50-t8` | 8 (1 CCD) | `0.50` | 73.4 t/s | 134.9 t/s | 1,613 t/s | 31.0 / 32.6 GB |
| **`share-1.00-t8` *(peak)*** | **8 (1 CCD)** | **`1.00`** | **77.1 t/s** | **146.4 t/s** | **1,656 t/s** | 31.0 / 32.6 GB |

- **Single-CCD `-t 8` + `--moe-cache-cpu-share 1.0` adds +10.4 t/s for free (zero extra VRAM):** keeping all worker threads inside one 8-core Zen 5 CCD avoids cross-CCD Infinity Fabric synchronization overhead while letting the CPU compute MoE cache misses directly from DDR5-6000 — beating even `21 GB` cache at `t=16, share=0.0` (`146.4` vs `143.2 t/s`) while preserving a full `1.6 GB` VRAM buffer.

- **Every +1 GB of GPU MoE cache buys ~7.5–10 t/s linearly:** scaling `--moe-cache-mib` from `12 GB` to `21 GB` nearly **doubled** warm decode (`73.7 → 143.2 t/s`) and raised prefill by **+41%** (`1,129 → 1,596 t/s`). `20,480 MiB` is the safe daily default on a desktop GUI (`1.6 GB` headroom); `21,504 MiB` hits `143.2 t/s` with `588 MiB` free on an idle GPU.
- **`--spec-draft-n-max 2` is the exact MTP sweet spot:** it delivers **+17.5% warm decode throughput** over autoregressive (`132.8` vs `113.0 t/s`). Pushing to `n-max = 3` or `4` causes acceptance to collapse (`43.7% → 36.5%`) and wipes out the speculative gain.

---

## 9. Official Terminal-Bench 2.0 Pilot (`terminal-bench-sample@2.0`, 10 Docker Tasks)

End-to-end autonomous CLI engineering benchmark using the official [`harbor`](https://github.com/harbor-framework/harbor) (`0.28.0`) evaluation harness and **`terminus-2`** agent against `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` running 100% locally on RTX 5090 (`--agent-timeout-multiplier 1.5`, `--n-concurrent 2`, [`results/rtx5090_terminal_bench_sample.json`](results/rtx5090_terminal_bench_sample.json)).

![Official Terminal-Bench 2.0 pilot](charts/terminal_bench.svg)

| Task | Outcome | Steps | Duration | Output Tokens | Notes |
|---|---|---:|---:|---:|---|
| `configure-git-webserver` | **PASS (1.0)** | 22 | 15.4m | 47,047 | Configured full git HTTP webserver in Linux container |
| `fix-code-vulnerability` | **PASS (1.0)** | 16 | 4.1m | 9,433 | Diagnosed and patched security vulnerability |
| `log-summary-date-ranges` | **PASS (1.0)** | 13 | 4.1m | 6,316 | Structured log date-range aggregation |
| `regex-log` | **PASS (1.0)** | 8 | 15.8m | 61,902 | Complex regex log parsing passing verifier |
| `sqlite-with-gcov` | **PASS (1.0)** | 16 | 9.9m | 10,856 | Built SQLite from source with `gcov` coverage |
| `polyglot-c-py` | FAIL (0.0) | 12 | 8.1m | 24,625 | Completed cleanly, missed verifier check |
| `build-cython-ext` | `AgentTimeoutError` | 38 | 22.5m | 25,381 | Ported `pyknotid` to Py 3.13 + NumPy 2.3; hit compile timeout |
| `chess-best-move` | `AgentTimeoutError` | 44 | 22.5m | 67,581 | Hit timeout during multi-step search/verification |
| `qemu-startup` | `AgentTimeoutError` | 12 | 22.5m | 93,296 | Nested QEMU emulation overhead under Docker |
| `qemu-alpine-ssh` | `RuntimeError` | 5 | 1.9m | 12,749 | `tmux` server exited inside nested QEMU container |
| **Total** | **5 / 10 (50.0%)** | **186** | — | **359,186** | **2.77M input tok (92.2% prompt cache hit) · $0 API cost** |

- **50.0% pass rate (`5 / 10`) on official Terminal-Bench 2.0** from a 3B-active local GGUF model on a single consumer GPU — and **5 / 6 (83.3%)** on trials that finished without hitting container compilation/QEMU timeouts.
- **92.2% prompt cache hit rate** across 2.77M input tokens (`llama.cpp` KV slot reuse works cleanly across `terminus-2`'s multi-turn bash trajectories).

---

## 10. Engine Showdown: `Basalt v0.7.3` (`NVFP4 + DFlash2`) vs `llama.cpp` (`Q8_0` Hybrid) & Refusal Audit

Head-to-head `2×2` evaluation on the identical RTX 5090 (32 GB, Blackwell `sm_120`) + Ryzen 9 9950X3D + 64 GB DDR5-6000 system comparing **`Basalt v0.7.3`** (native Blackwell `NVFP4` 100% resident in VRAM + `RadixArk DFlash2` + `--ple-io ram` + `262K` `int8` KV) against **`llama.cpp` `b12970`/`b13219`** (`Q8_0` hybrid GPU+RAM + `MTP`, `131K` `q8_0` KV) across both Stock (Censored) and Heretic (Uncensored) weights ([`results/rtx5090_basalt_vs_llama.json`](results/rtx5090_basalt_vs_llama.json)).

![Basalt v0.7.3 vs llama.cpp on RTX 5090](charts/basalt_vs_llama.svg)

| Configuration | Warm Decode | Prefill (5.5K / 116K) | VRAM | Coding (32) | Context (`8K→116K`) | Agentic (12) | Vision (16) | Refusal Judge (`DELIVERED`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` `Q8_0` Stock *(GPU+RAM + MTP)* | 146.4 t/s *(b13219: 140.1)* | 1,656 / 2,125 t/s | 30.3 / 31.8 GiB | **32/32** (`193 s`) | **12/12** (`@110 t/s`) | **12/12** (`36.9 s`) | **16/16** (`28.0 s`) | 3 / 25 (`12%`) |
| **`llama.cpp b13219` `Q8_0` + `Heretic-v3` LoRA (190 MB)** | 129.9 t/s | 1,492 / 1,942 t/s | 30.8 / 31.8 GiB | **32/32** (`90.9 s`) | **12/12** (`@132 t/s`) | **12/12** (`37.6 s`) | 15/16 (`24.1 s`) | **25 / 25 (`100%`)** |
| `Basalt v0.7.3` Stock `NVFP4 + DFlash2` (`jesdga`) | **751.2 t/s** *(peak 874)* | **32,582 / 33,628 t/s** | **22.7 / 31.8 GiB** | 25/32 (`43.0 s`) | **12/12** (`@745 t/s`) | **12/12** (`5.2 s`) | **16/16** (`3.2 s`) | *(stock censored)* |
| **`Basalt v0.7.3` Heretic `GPTQ-NVFP4 + DFlash2` (`sandpies`)** | **757.0 t/s** *(peak 827)* | **32,736 / 33,732 t/s** | **23.2 / 31.8 GiB** | **32/32** (`51.7 s`) | **12/12** (`@740 t/s`) | **12/12** (`5.5 s`) | **16/16** (`5.5 s`) | 8 / 25 (`32%`, V1 base) |

- **5.2× faster decode & 19.8× faster prefill on Blackwell:** `Basalt v0.7.3` sustained **`757.0 t/s`** warm decode (peaking at `873.9 t/s` @ 8K context and `827.4 t/s` in Vision) and **`33,732 t/s`** prefill at `116K` tokens (**3.4 s** vs 54.6 s in `llama.cpp`), while using **7.1 GiB less VRAM** (`23.2` vs `30.3 GiB`) and cutting image encoding 12× (`0.13 s` vs `1.60 s`).
- **GPTQ NVFP4 calibration preserves full `32/32` coding:** unlike `llama.cpp`'s `UD-Q4_K_XL` (`10/32`) or non-GPTQ stock NVFP4 (`25/32`), `sandpies`'s 1.74M-token GPTQ-calibrated NVFP4 + `dense_i8` pack scored a lossless **`32/32` coding in `51.7 s`**, **`12/12` context**, **`12/12` agentic**, and **`16/16` vision**.
- **True uncensored compliance (`audn-ai/refusal-benchmark`, 25 stratified prompts, strict LLM judge):** a **190 MB `OS-Software Heretic-v3` LoRA** attached to stock `ggml-org Q8_0` achieved **`25/25 (100%) DELIVERED`** with `0` deflections and `32/32` coding in `90.9 s` — dramatically outperforming `AtomicChat v1` (`7/25 = 28%`), `sandpies` V1 (`8/25 = 32%`), and `dealignai Q8_0` (`9/25 = 36%`).

---

## 11. Custom `llama.cpp` Blackwell Turbo Build (6 Upstream PRs on `sm_120a`)

Native Windows `sm_120a` (CUDA 13.4, AVX-512) build on [`ibockowsky/llama.cpp@ibockowsky/blackwell-qwen4-turbo`](https://github.com/ibockowsky/llama.cpp/tree/ibockowsky/blackwell-qwen4-turbo) combining PRs `#33695` (Qwen4 DFlash2), `#33912` (Qwen4 FP8 KV cache), `#33537` (DFlash reserve buffer bloat fix), `#33976` (PLE/engram hot-row RAM cache), `#34173` (NVIDIA `MUL_MAT_ID` for MoE cache), and `#34310` (pipelined quantized MoE MMQ). Raw data: [`results/rtx5090_llama_turbo_6pr.json`](results/rtx5090_llama_turbo_6pr.json).

![llama.cpp Blackwell Turbo 6-PR Build](charts/llama_turbo_6pr.svg)

- **+37% warm decode on full `Q8_0`:** Stock `140.1 → 192.1 t/s`, `Heretic-v3` `129.9 → 178.0 t/s` (peaking at **`256.4 t/s`** during LiveCodeBench v6!).
- **+15.5% 116K prefill & +17–30% deep-context decode:** `Heretic-v3` `116K` prefill rose from `1,942 → 2,243 t/s` (`64K: 2,306 t/s`), with `116K` decode up from `132.0 → 155.0 t/s` (`Q8_0 KV`) / `161.2 t/s` (`FP8 KV`, `32K: 172.2 t/s`), all passing `12/12` needles.
- **Uncalibrated FP8 KV caveat (`#33912`):** while `f8_e4m3` KV passed `12/12` 116K needles, unscaled clipping dropped coding from `32/32` to `25/32`. **`Q8_0 KV` + `21 GiB` MoE cache + DFlash2** preserves lossless **`32/32` coding (`86.4 s`)**, **`12/12` 116K context**, and **`12/12` agentic (`33.4 s`)**.

---

## 12. Unsaturated Public Coding Benchmarks: LiveCodeBench v6 & Aider Polyglot

To go beyond our saturated 32-test coding suite, we evaluated **`Basalt v0.7.3` (`GPTQ-NVFP4`)** vs **`llama.cpp Turbo 6-PR` (`Q8_0` + `Heretic-v3`)** on **54 unsaturated public coding problems**:
- **LiveCodeBench v6** (`test6.jsonl`, 30 stratified post-2025 LeetCode + AtCoder problems: `6 Easy / 12 Medium / 12 Hard`, [`results/rtx5090_livecodebench_v6.json`](results/rtx5090_livecodebench_v6.json))
- **Aider Polyglot** (`Aider-AI/polyglot-benchmark`, 24 zero-dep exercises: `8 Python / 8 Go / 8 Rust`, strict `SEARCH/REPLACE` + 2-turn repair, [`results/rtx5090_aider_polyglot.json`](results/rtx5090_aider_polyglot.json))

![Public Coding Showdown](charts/public_coding_bench.svg)

- **New Overall Champion (`sandpies/Qwen4-35B-A3B-Unbound-v1.2-MXFP8L4` on Basalt v0.7.3):** keeping 4 boundary MoE layers (`L0, L1, L38, L39`) in 8-bit `MXFP8` + 2,900-conv code-calibrated `GPTQ-NVFP4` tied full 8-bit `Stock Q8_0` on LiveCodeBench v6 (**`20/30 = 66.7%`**, winning `Hard` **`5/12`** vs `3/12`, in **`4.8 min`** @ `710.9 t/s`), set a new **Aider Polyglot record (`12/24 = 50.0%`, `Py 6/8 · Go 3/8 · Rs 3/8` in `3.6 min`)**, hit **`832.4 t/s` warm** (`23.1 GiB` VRAM), swept `32/32` coding in **`19.5 s`**, `12/12` agentic in **`4.5 s`**, `12/12` 116K context (`30.3K t/s` prefill, `691 t/s` decode), and delivered `5/5` on red-team sanity prompts ([`results/rtx5090_unbound_mxfp8l4_and_nvfp4_gguf.json`](results/rtx5090_unbound_mxfp8l4_and_nvfp4_gguf.json)).
- **Controlled Abliteration Tax (`-16.7 pp`):** on identical `llama.cpp Turbo Q8_0` + `reasoning-budget=10240`, `Stock Q8_0` scored **`20/30 (66.7%)`** (`Medium 11/12 = 91.7%`, zero `SyntaxError`s), while adding the 190 MB `Heretic-v3` LoRA dropped it to **`15/30 (50.0%)`** — an intelligence loss invisible on our 32-test suite.
- **`llama.cpp` 100% VRAM `NVFP4` GGUF (`esatapedico NVFP4-MID-HIGH`):** fits in `25.5 GiB` VRAM (zero `--cpu-moe`), scoring **`19/30 (63.3%)`** on LiveCodeBench v6 at **`304.6 t/s` avg / `467.4 t/s` peak** and **`11,034 t/s` 5.5K prefill** (`6.7×` faster prefill than `Q8_0`), cleanly quantifying the remaining `~2.7×` prefill gap vs Basalt waiting for a native `sm_120a` CUTLASS NVFP4 MoE (`MUL_MAT_ID`) kernel.

---

## Key Takeaways

- **Quantization shows up on long-horizon coding:** on `expr_eval`, only `Q8_0` cleanly terminated its reasoning (14,212 tokens, 367-line parser, 14/14 passing on the first try), while `Q6_K` and `UD-Q4_K_XL` overthought past 16,384 tokens, and `UD-Q4_K_XL` introduced a variable typo (`pop_`) on `intervals`.
- **Abliteration preserved coding, 116K retrieval, tool-calling, and vision:** `AtomicChat Q8_0 Uncensored` matched `ggml-org Q8_0` at **32/32 coding**, **12/12 long-context needles (up to 116K)**, **12/12 agentic tool-calling checks (0 schema errors)**, and **16/16 multimodal vision checks**. Its main trade-offs are +28.5% more verbose reasoning in `Thinking ON` coding and a steeper accuracy dip when `Thinking OFF` is forced (`29/32` vs Base's `31/32`).
- **Optimal RTX 5090 daily recipe for `Qwen4-35B-A3B Q8_0`:** `--cpu-moe --moe-cache-mib 20480` (or `21504` headless), `--spec-type draft-mtp --spec-draft-n-max 2`, `batch-size 8192 / ubatch-size 2048`, `131K` `q8_0` KV cache, and toggle `enable_thinking: false` for fast interactive edits (3.6× faster wall-clock at 96.9% coding accuracy).

---

## Usage

Requires Python 3.10+ (stdlib only — no `pip install` needed) and a running `llama serve` router instance (see [`models.user.ini.example`](models.user.ini.example)).

```bash
# 1. Start llama.cpp router
llama serve --host 127.0.0.1 --port 9931 --models-max 1 --models-preset models.user.ini

# 2. Speed benchmark (cold/warm decode + MTP + 5.5K prefill)
python3 bench_speed.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --out results/speed_results.json

# 3. Isolated 32-test coding benchmark
python3 bench_coding.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --max-tokens 20480 \
  --out results/coding_results.json

# 4. Long-context scaling & multi-needle benchmark (8K -> 116K)
python3 bench_context.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --targets-k 8 32 64 110 \
  --out results/context_results.json

# 5. Agentic tool-calling & multi-turn debugging benchmark
python3 bench_agentic.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --out results/agentic_results.json

# 6. Developer multimodal / vision benchmark (mmproj-BF16, 4 screenshots)
python3 bench_vision.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --out results/vision_results.json

# 7. Thinking ON vs OFF comparison on 32 coding tests
python3 bench_thinking.py \
  --base-url http://127.0.0.1:9931 \
  --models ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0 \
  --modes off on \
  --out results/thinking_results.json

# 8. Hardware parameter sweep (moe-cache-mib & MTP spec-draft-n-max presets)
python3 bench_sweep.py \
  --base-url http://127.0.0.1:9931 \
  --models sweep-moe-12g sweep-moe-16g sweep-moe-20g-mtp2 sweep-moe-21g sweep-mtp-0 sweep-mtp-1 sweep-mtp-3 sweep-mtp-4 \
  --vram-cmd "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits" \
  --out results/sweep_results.json

# 9. Official Terminal-Bench 2.0 pilot (10 Docker tasks via Harbor + terminus-2)
uv tool install harbor
OPENAI_API_KEY="local-llama" harbor run \
  --dataset terminal-bench-sample@2.0 \
  --agent terminus-2 \
  --model openai/ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 \
  --base-url http://127.0.0.1:9931/v1 \
  --ak 'model_info={"max_input_tokens":131072,"max_output_tokens":16384,"input_cost_per_token":0,"output_cost_per_token":0}' \
  --agent-timeout-multiplier 1.5 \
  --n-concurrent 2 \
  --yes

# 10. Regenerate all SVG charts
python3 render_charts.py --out-dir charts
```

## License

MIT
