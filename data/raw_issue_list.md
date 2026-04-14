# Raw Issue List — vLLM Config-Related Failures

Collected 2026-04-14 from vllm-project/vllm GitHub issues.
Keywords searched: OOM, gpu_memory_utilization, tensor_parallel_size, max_model_len, quantization, kv cache, pipeline_parallel, enforce_eager, CUDA error, batch size, config crash.

---

## Shortlisted Issues (36 candidates)

These are the configuration-related candidates retained after removing
non-config/runtime-noise cases from the initial search pass.

### Category A — Resource / Parallelism Mismatch

| # | Issue | Title | Key Params | Symptom |
|---|-------|-------|------------|---------|
| 1 | [#6152](https://github.com/vllm-project/vllm/issues/6152) | tensor_parallel_size>1 → CUDA reinit in forked subprocess | tensor_parallel_size | Crash — RuntimeError: Cannot re-initialize CUDA |
| 2 | [#23781](https://github.com/vllm-project/vllm/issues/23781) | CUDA illegal memory access on 2x RTX PRO 6000 with TP=2 | tensor_parallel_size=2 | CUDA illegal memory access error |
| 3 | [#14143](https://github.com/vllm-project/vllm/issues/14143) | Qwen2VL-2B fails with TP=4 + bitsandbytes quantization | tensor_parallel_size=4, quantization=bitsandbytes | Shape mismatch assert during model load |
| 4 | [#2419](https://github.com/vllm-project/vllm/issues/2419) | Qwen-14B-Chat-AWQ crashes with TP=2 (works TP=1) | tensor_parallel_size=2, quantization=awq | Ray worker dies on init |
| 5 | [#36772](https://github.com/vllm-project/vllm/issues/36772) | Docker Model Runner ignores TP config → starts world_size=1 | tensor_parallel_size (ignored) | OOM — model loads on single GPU |
| 6 | [#30128](https://github.com/vllm-project/vllm/issues/30128) | pipeline_parallel_size > 3 raises error in Ray cluster | pipeline_parallel_size | Crash on startup |
| 7 | [#9046](https://github.com/vllm-project/vllm/issues/9046) | custom_all_reduce 'invalid argument' with tensor parallelism | tensor_parallel_size | 'invalid argument' error during inference |
| 8 | [#35854](https://github.com/vllm-project/vllm/issues/35854) | 4x2080ti fail for Qwen3.5-35B (works on L20) | tensor_parallel_size=4, dtype=half, GPU arch | CUDA graph capture crash — GPU capability issue |

### Category B — Memory Pressure / OOM Risk

| # | Issue | Title | Key Params | Symptom |
|---|-------|-------|------------|---------|
| 9 | [#5274](https://github.com/vllm-project/vllm/issues/5274) | High gpu_memory_utilization→OOM, low→"no cache blocks" | gpu_memory_utilization | Narrow sweet spot — both too high and too low fail |
| 10 | [#18478](https://github.com/vllm-project/vllm/issues/18478) | OOM on loading despite enough VRAM (16gb model on 2x11gb) | max_model_len (default too high), tensor_parallel_size=2 | OOM on load — default max_model_len=32768 too large |
| 11 | [#22624](https://github.com/vllm-project/vllm/issues/22624) | 1.7B fp16 + 0.6B draft OOM on A800 with utilization=0.9 | gpu_memory_utilization=0.9, speculative decoding | OOM with spec decode despite plenty of VRAM |
| 12 | [#20745](https://github.com/vllm-project/vllm/issues/20745) | OOM on 8xH200 serving 72B VLM (default params too aggressive) | gpu_memory_utilization=0.95, default max params | OOM crash — 1TB+ VRAM still not enough with defaults |
| 13 | [#38516](https://github.com/vllm-project/vllm/issues/38516) | Panic on not enough VRAM for max seq len | max_model_len (default), gpu_memory_utilization | Hard fail at startup — KV cache can't fit max_model_len |
| 14 | [#37951](https://github.com/vllm-project/vllm/issues/37951) | KV cache memory error at 262K context (regression) | max_model_len=262144, speculative decoding | KV cache insufficient despite 96GB VRAM |
| 15 | [#27934](https://github.com/vllm-project/vllm/issues/27934) | V1 engine memory failures with 7B models on RTX 3060 12GB | gpu_memory_utilization, cpu_offload_gb, max_model_len | Multiple memory error patterns — cache blocks, OOM, stale memory |
| 16 | [#15664](https://github.com/vllm-project/vllm/issues/15664) | vLLM 0.8.2 OOM (worked in 0.7.3) | gpu_memory_utilization (0.5-0.96 all fail) | OOM regression across versions |
| 17 | [#26884](https://github.com/vllm-project/vllm/issues/26884) | Qwen3-VL-8B "No available memory for the cache blocks" | max_model_len, gpu_memory_utilization | No cache blocks available at startup |
| 18 | [#28292](https://github.com/vllm-project/vllm/issues/28292) | Llama-3.2-11B Vision OOM on deployment | max_model_len, gpu_memory_utilization | OOM deploying vision model |
| 19 | [#33155](https://github.com/vllm-project/vllm/issues/33155) | gptoss120B OOM after upgrading from v0.11.2 to v0.14.1 | max_model_len, gpu_memory_utilization=0.97 | OOM regression — worked on older version |

### Category C — Suspicious / Incompatible Combinations

| # | Issue | Title | Key Params | Symptom |
|---|-------|-------|------------|---------|
| 20 | [#28857](https://github.com/vllm-project/vllm/issues/28857) | Gemma3-AWQ: dtype deadlock — AWQ needs fp16, gemma3 rejects fp16 | quantization=awq, dtype, model_type=gemma3 | No valid dtype exists — impossible to start |
| 21 | [#5993](https://github.com/vllm-project/vllm/issues/5993) | GPTQ 8bit OOM — changing gpu_memory_utilization doesn't help | quantization=gptq, gpu_memory_utilization | OOM unaffected by memory utilization tuning |
| 22 | [#16128](https://github.com/vllm-project/vllm/issues/16128) | Mistral3.1-AWQ on 24G GPU — OOM + quant config not found | quantization=awq, dtype=half, gpu_memory_utilization=0.95, max_model_len=4096 | OOM + "Cannot find config file for awq" |
| 23 | [#10710](https://github.com/vllm-project/vllm/issues/10710) | bitsandbytes quantized model fails (KeyError for weight) | quantization=bitsandbytes | KeyError loading quantized weights |
| 24 | [#13612](https://github.com/vllm-project/vllm/issues/13612) | "Cannot find config file for gptq" | quantization=gptq (on non-GPTQ model) | ValueError — mismatched quantization flag |
| 25 | [#17513](https://github.com/vllm-project/vllm/issues/17513) | EAGLE TP>1 + enforce_eager errors | tensor_parallel_size>1, enforce_eager, speculative decoding | Error during speculative decode with TP>1 |
| 26 | [#34028](https://github.com/vllm-project/vllm/issues/34028) | "Unknown quantization" after vLLM upgrade (FP8 model) | quantization (FP8), version upgrade | "Found unknown quantization" error |

### Category D — Additional pass-2 candidates (new in Day 3)

| # | Issue | Title | Key Params | Symptom |
|---|-------|-------|------------|---------|
| 27 | [#22702](https://github.com/vllm-project/vllm/issues/22702) | Unexpected CUDA OOM with larger TP size | tensor_parallel_size, gpu_memory_utilization | OOM appears at higher TP despite same workload |
| 28 | [#33920](https://github.com/vllm-project/vllm/issues/33920) | GLM-4.7-Flash OOM during sampler warmup with TP | tensor_parallel_size, max_model_len, gpu_memory_utilization | OOM in dummy sampler warmup stage |
| 29 | [#322](https://github.com/vllm-project/vllm/issues/322) | Ray OOM in tensor parallel mode | tensor_parallel_size, swap_space | CPU/Ray OOM under TP |
| 30 | [#1111](https://github.com/vllm-project/vllm/issues/1111) | L4 GPUs fail when tensor_parallel_size > 1 | tensor_parallel_size, swap_space | Ray actor failure / OOM-like startup failure |
| 31 | [#2248](https://github.com/vllm-project/vllm/issues/2248) | No available memory for cache blocks after newer versions | gpu_memory_utilization, max_model_len | Cache-block allocation failure |
| 32 | [#14992](https://github.com/vllm-project/vllm/issues/14992) | No available memory for cache blocks on main branch | gpu_memory_utilization, max_model_len, tensor_parallel_size | Startup ValueError for KV cache memory |
| 33 | [#17431](https://github.com/vllm-project/vllm/issues/17431) | A800 with V1 gives no cache blocks error | VLLM_USE_V1, gpu_memory_utilization | V1 startup fails unless memory knobs changed |
| 34 | [#15228](https://github.com/vllm-project/vllm/issues/15228) | OOM regression for Qwen2.5 across versions | gpu_memory_utilization, max_model_len, enforce_eager | OOM/no-cache-block regressions |
| 35 | [#5569](https://github.com/vllm-project/vllm/issues/5569) | Bitsandbytes quantization not working as expected | quantization=bitsandbytes, enforce_eager | Gibberish output / instability until eager mode |
| 36 | [#17367](https://github.com/vllm-project/vllm/issues/17367) | Cannot use GPTQ quantized model with newer vLLM | quantization=gptq | GPTQ kernel/load failure after version upgrade |

---

## Excluded After Review

- `#31005` — useful operational context, but primarily a misleading-diagnostics issue rather than a configuration failure.
- `#12610` — memory leak over time without a clear config-change trigger.

---

## Search Queries Used

1. `OOM gpu_memory_utilization` (15 results)
2. `tensor_parallel_size error` (15 results)
3. `max_model_len OOM` (15 results)
4. `quantization config error` (15 results)
5. `kv cache memory` (15 results)
6. `enforce_eager` (15 results)
7. `CUDA error tensor parallel GPU` (1 result)
8. `No available memory for the cache blocks` (10 results)
9. `pipeline_parallel_size` (10 results)

Total unique issues reviewed: ~95+
Shortlisted for labeling: 36
