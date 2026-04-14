# ConfigDiffGuard Rule Spec (Day 5 Frozen)

This document freezes the first MVP rule logic for ConfigDiffGuard.
It is grounded in the labeled vLLM issue set and is the source of truth
for implementation work starting on Day 6.

## Scope

ConfigDiffGuard warns on risky configuration diffs that are visible from:

- the old config
- the new config
- optional environment metadata such as `gpu_count`, `gpu_type`, and `version`

It does not try to explain:

- pure runtime bugs with no config trigger
- memory leaks with no relevant config change
- issues where the main signal is a misleading log message

## Tracked Parameters

- `tensor_parallel_size`
- `pipeline_parallel_size`
- `gpu_memory_utilization`
- `max_model_len`
- `quantization`
- `dtype`
- `enforce_eager`
- speculative-decoding and draft-model settings
- `cpu_offload_gb`
- `swap_space`
- `VLLM_USE_V1`
- `version`
- `gpu_count` and `gpu_type` from environment metadata

## Severity Rubric

- `LOW`: small or weakly supported risk; proceed only after manual review.
- `MEDIUM`: known risky change pattern; validate before deployment.
- `HIGH`: strong match to repeated real failures; block and verify before deployment.

## Rule Family 1 — Resource / Parallelism Mismatch

### R1.1

**Trigger:** `tensor_parallel_size` increases and `gpu_count` is known and the
new TP value is greater than `gpu_count`

**Severity:** `HIGH`

**Grounded in:** `#30128`, `#36772`, `#1111`

### R1.2

**Trigger:** `tensor_parallel_size` increases and `gpu_count` is unknown

**Severity:** `MEDIUM`

**Grounded in:** `#6152`, `#9046`, `#23781`

### R1.3

**Trigger:** `pipeline_parallel_size` increases above `3`

**Severity:** `HIGH`

**Grounded in:** `#30128`

### R1.4

**Trigger:** `tensor_parallel_size` or `pipeline_parallel_size` increases on
older or explicitly constrained GPUs in environment metadata

**Severity:** `HIGH`

**Fallback severity if metadata is missing:** `MEDIUM`

**Grounded in:** `#35854`, `#1111`

## Rule Family 2 — Memory Pressure Risk

### M2.1

**Trigger:** `max_model_len` increases by at least `2x`

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** resulting `gpu_memory_utilization >= 0.90` or
resulting `max_model_len >= 65536`

**Grounded in:** `#18478`, `#38516`, `#37951`, `#14992`

### M2.2

**Trigger:** `gpu_memory_utilization` increases by at least `0.05`

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** resulting utilization is `>= 0.95`

**Grounded in:** `#5274`, `#20745`, `#33155`

### M2.3

**Trigger:** speculative decoding or draft-model settings are newly enabled

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** `gpu_memory_utilization >= 0.90` or
`max_model_len >= 32768`

**Grounded in:** `#22624`, `#37951`, `#33920`

### M2.4

**Trigger:** `VLLM_USE_V1` changes from off/unset to on

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** paired with `gpu_memory_utilization >= 0.90` or a
`max_model_len` increase

**Grounded in:** `#17431`, `#27934`, `#15228`

## Rule Family 3 — Suspicious / Incompatible Combinations

### C3.1

**Trigger:** `quantization` changes to or between `awq`, `gptq`,
`bitsandbytes`, or `fp8`

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** combined with any TP increase or version change

**Grounded in:** `#10710`, `#13612`, `#34028`, `#17367`, `#14143`

### C3.2

**Trigger:** `quantization == awq` and `dtype` is set to a value outside
`{float16, half, fp16}`

**Severity:** `HIGH`

**Grounded in:** `#28857`, `#16128`

### C3.3

**Trigger:** `quantization == bitsandbytes` and `enforce_eager` is unset or
false

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** paired with a TP increase

**Grounded in:** `#5569`, `#14143`

### C3.4

**Trigger:** speculative decoding is enabled together with a TP increase and
`enforce_eager`

**Severity:** `MEDIUM`

**Escalate to `HIGH` if:** the model is already quantized or memory settings
are aggressive

**Grounded in:** `#17513`

## Frozen MVP Priorities

- Implement family 1 first on Day 7.
- Implement family 2 second on Day 8.
- Implement family 3 third on Day 9.
- Do not add extra rule families until these rules work end-to-end.
