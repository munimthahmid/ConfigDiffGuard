# Failure Patterns

Recurring configuration-related failure patterns observed in vLLM GitHub issues.

---

## Pattern 1 — Resource / Parallelism Mismatch

**Description:**
Failures where parallelism-related settings are inconsistent with hardware/runtime capabilities, or where the runtime behaves as if requested parallelism was not correctly applied. This often appears when increasing `tensor_parallel_size` or `pipeline_parallel_size`, especially across heterogeneous GPU environments.

**Key parameters:**
- `tensor_parallel_size`
- `pipeline_parallel_size`
- GPU count (from environment)
- `swap_space` (for Ray/host memory pressure side effects)
- GPU architecture/class (`gpu_type`)

**Typical symptoms:**
- CUDA illegal memory access or invalid argument errors after raising TP/PP
- startup failures when TP/PP exceeds practical limits
- Ray actor crashes or host-memory/OOM side effects under TP
- misleading TP/PP diagnostics causing unsafe tuning choices
- model unexpectedly starting with lower world size than requested

**Observed frequency in current labeled set:** 8 / 36 issues

**Representative issues:**
- `#6152`, `#23781`, `#30128`, `#36772`, `#9046`, `#1111`

**Implication for ConfigDiffGuard rules:**
Treat upward TP/PP changes as high-risk unless environment evidence supports them. Escalate further when GPU count or architecture compatibility is unknown.

---

## Pattern 2 — Memory Pressure Risk

**Description:**
Failures where memory-related knobs combine into a fragile region: small config changes (or version/engine changes) can flip behavior between startup success, OOM, and "no available cache blocks." The highest-risk trigger is usually aggressive `max_model_len` with high `gpu_memory_utilization`.

**Key parameters:**
- `max_model_len`
- `gpu_memory_utilization`
- speculative decoding / draft-model settings
- execution mode and engine/version context (`enforce_eager`, `VLLM_USE_V1`, version)

**Typical symptoms:**
- startup `ValueError: No available memory for the cache blocks`
- OOM during initialization, sampler warmup, or first requests
- regressions across vLLM versions with same nominal config
- unstable behavior where both lower and higher utilization can fail for different reasons

**Observed frequency in current labeled set:** 17 / 36 issues

**Representative issues:**
- `#5274`, `#18478`, `#38516`, `#2248`, `#14992`, `#15228`

**Implication for ConfigDiffGuard rules:**
Model any increase in context length or memory utilization as a compound-risk event. Add stronger penalties for long-context increases and for configs already near high utilization.

---

## Pattern 3 — Suspicious / Incompatible Combinations

**Description:**
Failures where specific feature combinations are internally inconsistent or unsupported (especially quantization mode, model family, dtype, and runtime mode/version). These are often hard failures at load/startup time and are less recoverable by simple tuning.

**Key parameters:**
- `quantization` mode (`awq`, `gptq`, `bitsandbytes`, FP8 variants)
- `dtype`
- model family/type
- execution mode and version (`enforce_eager`, version)
- occasionally TP interaction with quantization/spec decode

**Typical symptoms:**
- missing or unknown quantization config errors
- key/shape mismatch while loading quantized weights
- impossible dtype constraints for chosen quantization/model pair
- load/runtime failure after version upgrade for previously working quantized setup

**Observed frequency in current labeled set:** 11 / 36 issues

**Representative issues:**
- `#28857`, `#10710`, `#13612`, `#34028`, `#17367`, `#5569`

**Implication for ConfigDiffGuard rules:**
Implement explicit compatibility checks for quantization+dtype+model combinations. Flag quantization-mode changes as medium/high risk by default, and raise to high when paired with TP increases or version upgrades.

---

## Pattern Confidence Notes

- **Highest confidence:** Memory pressure risk (largest cluster, repeated signatures across versions and hardware).
- **High confidence:** Incompatible combinations (clear deterministic startup/load errors).
- **Medium-high confidence:** Resource/parallelism mismatch (strong pattern, but some cases depend on hardware/runtime details not visible in config alone).
- **Scope guard:** diagnostic-only and non-config runtime issues were excluded from the frozen labeled set.
