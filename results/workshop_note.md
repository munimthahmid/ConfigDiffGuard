# ConfigDiffGuard: Detecting Risky vLLM Configuration Diffs from Grounded Failure Patterns

## Abstract

Large-model serving systems are highly sensitive to configuration changes, yet many deployment failures only become visible after rollout. This note presents ConfigDiffGuard, a lightweight CLI that compares an old vLLM configuration against a new one and flags risky changes using warning rules grounded in real GitHub issue reports. The project uses a manually labeled sample of 36 configuration-related vLLM failures, clusters them into three recurring families, and implements explainable rules for resource or parallelism mismatch, memory pressure risk, and suspicious or incompatible combinations. The resulting MVP is not a verifier, but it demonstrates that a small grounded detector can catch representative risky config diffs before deployment.

## 1. Motivation

LLM serving stacks are operationally fragile because small config changes can have outsized effects. Increasing tensor parallelism, extending context length, raising GPU memory utilization, or switching quantization mode may look like a one-line change, but can trigger startup crashes, cache allocation failures, or subtle incompatibilities. In practice, these failures are often rediscovered by operators in staging or production.

This project asks whether recurring failure patterns from real issue reports can be distilled into a small pre-deployment detector. The goal is not to solve every vLLM bug. The goal is to provide a narrow, explainable warning layer that catches some of the most common risky config transitions before rollout.

## 2. Methodology

The project proceeded in four stages.

1. Issue collection and labeling. A set of vLLM GitHub issues was manually reviewed and filtered down to 36 configuration-sensitive cases. Each issue was labeled with related parameters, symptom, suspected root cause, failure pattern, severity, and notes.
2. Pattern extraction. The labeled cases were clustered into three families: resource or parallelism mismatch, memory pressure risk, and suspicious or incompatible combinations.
3. Rule freezing. A small MVP rule set was written in advance to keep scope tight. Each rule was tied back to grounded issue patterns rather than invented from scratch.
4. Implementation and evaluation. A Python CLI was built to parse YAML or JSON configs, extract tracked parameters, diff the tracked fields, run all implemented warning families, and render a scored risk report. Representative example cases were then checked against the intended rule hits.

## 3. Findings

Three patterns dominated the labeled sample.

- Memory pressure risk was the largest family with 17 cases, often involving long context, high `gpu_memory_utilization`, speculative decoding, or version-sensitive memory regressions.
- Suspicious or incompatible combinations covered 11 cases and centered on quantization-sensitive paths such as AWQ dtype constraints, bitsandbytes execution-mode fragility, and speculative decoding with tensor parallelism.
- Resource or parallelism mismatch covered 8 cases and reflected failures where tensor or pipeline parallelism exceeded hardware or runtime constraints.

These clusters were strong enough to support a small detector without expanding into a full rule engine or benchmarking platform.

## 4. Tool

ConfigDiffGuard takes three inputs: an old config, a new config, and an optional environment file. It tracks a focused parameter set including `tensor_parallel_size`, `pipeline_parallel_size`, `max_model_len`, `gpu_memory_utilization`, `quantization`, `dtype`, `enforce_eager`, `speculative_decoding`, `draft_model`, `VLLM_USE_V1`, `gpu_count`, and `gpu_type`.

The current implementation provides:

- diff extraction for tracked parameters
- 12 executable warning rules across 3 families
- severity scoring and report guidance
- representative examples plus an evaluation script

The representative evaluation suite currently reports 5 out of 5 intended cases passing, including full-stack risky upgrades, V1 memory regressions, pipeline-parallel limit breaches, AWQ dtype incompatibility, and bitsandbytes without eager mode.

## 5. Limitations

This project is intentionally narrow.

- The rules are heuristic and grounded in a manually curated issue sample.
- The evaluation covers representative examples rather than the full labeled dataset.
- Severity scoring is simple and designed for readability rather than calibration.
- The tool does not suggest fixed values or guarantee a config is safe.

Even with those limitations, the project shows that real failure reports can be converted into a compact and shareable systems artifact.

## 6. Next Steps

Natural extensions include benchmarking against the full labeled dataset, adding false-positive analysis, expanding environment modeling, and generating suggestion text for safer alternative settings. A stronger follow-on version could also compare behavior across vLLM versions more explicitly and broaden the dataset beyond manually collected issues.
