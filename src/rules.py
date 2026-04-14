"""Rule specifications and executable checks for ConfigDiffGuard.

The current implementation covers three rule families:
- resource / parallelism mismatch
- memory pressure risk
- suspicious / incompatible combinations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

Severity = Literal["LOW", "MEDIUM", "HIGH"]

HIGH_UTILIZATION: Final[float] = 0.90
VERY_HIGH_UTILIZATION: Final[float] = 0.95
LONG_CONTEXT: Final[int] = 32768
VERY_LONG_CONTEXT: Final[int] = 65536
MAJOR_CONTEXT_INCREASE_FACTOR: Final[float] = 2.0
MAJOR_UTILIZATION_INCREASE: Final[float] = 0.05
PIPELINE_PARALLEL_HARD_LIMIT: Final[int] = 3

AWQ_ALLOWED_DTYPES: Final[tuple[str, ...]] = ("float16", "half", "fp16")
QUANTIZATION_MODES: Final[tuple[str, ...]] = ("awq", "gptq", "bitsandbytes", "fp8")

TRACKED_PARAMS: Final[tuple[str, ...]] = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "gpu_memory_utilization",
    "max_model_len",
    "quantization",
    "dtype",
    "enforce_eager",
    "speculative_decoding",
    "draft_model",
    "cpu_offload_gb",
    "swap_space",
    "VLLM_USE_V1",
    "version",
    "gpu_count",
    "gpu_type",
)


@dataclass(frozen=True, slots=True)
class RuleSpec:
    rule_id: str
    family: str
    severity: Severity
    trigger: str
    escalation: str | None
    rationale: str
    grounded_issues: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RiskWarning:
    rule_id: str
    family: str
    severity: Severity
    summary: str
    reason: str
    evidence: tuple[str, ...]


RULE_SPECS: Final[tuple[RuleSpec, ...]] = (
    RuleSpec(
        rule_id="R1.1",
        family="resource_parallelism_mismatch",
        severity="HIGH",
        trigger=(
            "tensor_parallel_size increases and gpu_count is known and the "
            "new tensor_parallel_size exceeds gpu_count"
        ),
        escalation=None,
        rationale="Requested tensor parallelism exceeds available hardware.",
        grounded_issues=(30128, 36772, 1111),
    ),
    RuleSpec(
        rule_id="R1.2",
        family="resource_parallelism_mismatch",
        severity="MEDIUM",
        trigger="tensor_parallel_size increases and gpu_count is unknown",
        escalation=None,
        rationale=(
            "TP increases are failure-prone even when the exact hardware limit "
            "is not visible."
        ),
        grounded_issues=(6152, 9046, 23781),
    ),
    RuleSpec(
        rule_id="R1.3",
        family="resource_parallelism_mismatch",
        severity="HIGH",
        trigger="pipeline_parallel_size increases above 3",
        escalation=None,
        rationale="The labeled set contains a direct startup failure above this range.",
        grounded_issues=(30128,),
    ),
    RuleSpec(
        rule_id="R1.4",
        family="resource_parallelism_mismatch",
        severity="HIGH",
        trigger=(
            "tensor_parallel_size or pipeline_parallel_size increases on older "
            "or explicitly constrained GPUs in environment metadata"
        ),
        escalation="Fallback to MEDIUM when GPU metadata is missing.",
        rationale="Parallelism changes are hardware-sensitive, not just count-sensitive.",
        grounded_issues=(35854, 1111),
    ),
    RuleSpec(
        rule_id="M2.1",
        family="memory_pressure_risk",
        severity="MEDIUM",
        trigger="max_model_len increases by at least 2x",
        escalation=(
            "Raise to HIGH when resulting gpu_memory_utilization >= 0.90 or "
            "resulting max_model_len >= 65536."
        ),
        rationale="Large context jumps repeatedly correlate with KV-cache failures.",
        grounded_issues=(18478, 38516, 37951, 14992),
    ),
    RuleSpec(
        rule_id="M2.2",
        family="memory_pressure_risk",
        severity="MEDIUM",
        trigger="gpu_memory_utilization increases by at least 0.05",
        escalation="Raise to HIGH when resulting gpu_memory_utilization >= 0.95.",
        rationale="Higher utilization pushes configs into fragile OOM/no-cache regimes.",
        grounded_issues=(5274, 20745, 33155),
    ),
    RuleSpec(
        rule_id="M2.3",
        family="memory_pressure_risk",
        severity="MEDIUM",
        trigger="speculative decoding or draft-model settings are newly enabled",
        escalation=(
            "Raise to HIGH when gpu_memory_utilization >= 0.90 or "
            "max_model_len >= 32768."
        ),
        rationale="Speculative decoding adds extra memory pressure beyond the base model.",
        grounded_issues=(22624, 37951, 33920),
    ),
    RuleSpec(
        rule_id="M2.4",
        family="memory_pressure_risk",
        severity="MEDIUM",
        trigger="VLLM_USE_V1 changes from off/unset to on",
        escalation=(
            "Raise to HIGH when paired with gpu_memory_utilization >= 0.90 "
            "or a max_model_len increase."
        ),
        rationale="Engine changes can shift memory behavior enough to break prior configs.",
        grounded_issues=(17431, 27934, 15228),
    ),
    RuleSpec(
        rule_id="C3.1",
        family="incompatible_combination",
        severity="MEDIUM",
        trigger=(
            "quantization changes to or between awq, gptq, bitsandbytes, or fp8"
        ),
        escalation="Raise to HIGH when combined with a TP increase or version change.",
        rationale="Quantization-mode changes are a recurring incompatibility source.",
        grounded_issues=(10710, 13612, 34028, 17367, 14143),
    ),
    RuleSpec(
        rule_id="C3.2",
        family="incompatible_combination",
        severity="HIGH",
        trigger=(
            "quantization == awq and dtype is outside {float16, half, fp16}"
        ),
        escalation=None,
        rationale="AWQ has hard dtype compatibility constraints in the labeled set.",
        grounded_issues=(28857, 16128),
    ),
    RuleSpec(
        rule_id="C3.3",
        family="incompatible_combination",
        severity="MEDIUM",
        trigger="quantization == bitsandbytes and enforce_eager is unset or false",
        escalation="Raise to HIGH when paired with a TP increase.",
        rationale="Bitsandbytes repeatedly shows execution-mode fragility.",
        grounded_issues=(5569, 14143),
    ),
    RuleSpec(
        rule_id="C3.4",
        family="incompatible_combination",
        severity="MEDIUM",
        trigger=(
            "speculative decoding is enabled together with a TP increase and "
            "enforce_eager"
        ),
        escalation=(
            "Raise to HIGH when the model is already quantized or memory "
            "settings are aggressive."
        ),
        rationale="This combination produced combination-specific failures in the set.",
        grounded_issues=(17513,),
    ),
)

RULE_SPEC_BY_ID: Final[dict[str, RuleSpec]] = {spec.rule_id: spec for spec in RULE_SPECS}

CONSTRAINED_GPU_MARKERS: Final[tuple[str, ...]] = (
    "l4",
    "t4",
    "2080",
    "p100",
    "v100",
)


def grouped_rule_specs() -> dict[str, tuple[RuleSpec, ...]]:
    """Return the frozen rule specs grouped by family for later use."""

    grouped: dict[str, list[RuleSpec]] = {}
    for spec in RULE_SPECS:
        grouped.setdefault(spec.family, []).append(spec)
    return {family: tuple(specs) for family, specs in grouped.items()}


def evaluate_all_rules(
    old_params: dict[str, Any],
    new_params: dict[str, Any],
    env_params: dict[str, Any] | None = None,
) -> list[RiskWarning]:
    """Run every implemented rule family over one config diff."""

    warnings: list[RiskWarning] = []
    warnings.extend(
        evaluate_resource_parallelism(
            old_params=old_params,
            new_params=new_params,
            env_params=env_params,
        )
    )
    warnings.extend(
        evaluate_memory_pressure(
            old_params=old_params,
            new_params=new_params,
        )
    )
    warnings.extend(
        evaluate_incompatible_combinations(
            old_params=old_params,
            new_params=new_params,
        )
    )
    return warnings


def evaluate_resource_parallelism(
    old_params: dict[str, Any],
    new_params: dict[str, Any],
    env_params: dict[str, Any] | None = None,
) -> list[RiskWarning]:
    """Evaluate resource/parallelism mismatch rules."""

    env_params = env_params or {}
    warnings: list[RiskWarning] = []

    old_tp = _coerce_int(old_params.get("tensor_parallel_size"), default=1)
    new_tp = _coerce_int(new_params.get("tensor_parallel_size"), default=1)
    old_pp = _coerce_int(old_params.get("pipeline_parallel_size"), default=1)
    new_pp = _coerce_int(new_params.get("pipeline_parallel_size"), default=1)

    gpu_count = _coerce_int(
        env_params.get("gpu_count", new_params.get("gpu_count")),
        default=None,
    )
    gpu_type = _coerce_str(env_params.get("gpu_type", new_params.get("gpu_type")))

    if new_tp > old_tp:
        evidence = (f"tensor_parallel_size: {old_tp} -> {new_tp}",)
        if gpu_count is not None and new_tp > gpu_count:
            warnings.append(
                _build_warning(
                    "R1.1",
                    summary="tensor_parallel_size exceeds available GPUs",
                    reason="Requested tensor parallelism is higher than the known GPU count.",
                    evidence=evidence + (f"gpu_count: {gpu_count}",),
                )
            )
        elif gpu_count is None:
            warnings.append(
                _build_warning(
                    "R1.2",
                    summary="tensor_parallel_size increased without GPU count confirmation",
                    reason="TP increases are risky when the deployment GPU count is unknown.",
                    evidence=evidence,
                )
            )

    if new_pp > old_pp and new_pp > PIPELINE_PARALLEL_HARD_LIMIT:
        warnings.append(
                _build_warning(
                    "R1.3",
                    summary="pipeline_parallel_size moved beyond the current safety limit",
                    reason="The labeled issue set contains a direct startup failure above this range.",
                    evidence=(
                        f"pipeline_parallel_size: {old_pp} -> {new_pp}",
                    f"current_limit: {PIPELINE_PARALLEL_HARD_LIMIT}",
                ),
            )
        )

    if (new_tp > old_tp or new_pp > old_pp) and _is_constrained_gpu(gpu_type):
        warnings.append(
            _build_warning(
                "R1.4",
                summary="parallelism increased on a likely constrained GPU family",
                reason="Older or tighter GPU classes show more TP/PP failures in the labeled set.",
                evidence=tuple(
                    item
                    for item in (
                        f"tensor_parallel_size: {old_tp} -> {new_tp}" if new_tp > old_tp else None,
                        f"pipeline_parallel_size: {old_pp} -> {new_pp}" if new_pp > old_pp else None,
                        f"gpu_type: {gpu_type}" if gpu_type else None,
                    )
                    if item is not None
                ),
            )
        )

    return warnings


def evaluate_memory_pressure(
    old_params: dict[str, Any],
    new_params: dict[str, Any],
) -> list[RiskWarning]:
    """Evaluate memory-pressure rules."""

    warnings: list[RiskWarning] = []

    old_max_len = _coerce_int(old_params.get("max_model_len"), default=None)
    new_max_len = _coerce_int(new_params.get("max_model_len"), default=None)
    old_util = _coerce_float(old_params.get("gpu_memory_utilization"), default=None)
    new_util = _coerce_float(new_params.get("gpu_memory_utilization"), default=None)

    old_spec_enabled = _speculative_decoding_enabled(old_params)
    new_spec_enabled = _speculative_decoding_enabled(new_params)

    old_v1 = _coerce_bool(old_params.get("VLLM_USE_V1"), default=False)
    new_v1 = _coerce_bool(new_params.get("VLLM_USE_V1"), default=False)

    if (
        old_max_len is not None
        and new_max_len is not None
        and old_max_len > 0
        and new_max_len >= int(old_max_len * MAJOR_CONTEXT_INCREASE_FACTOR)
    ):
        severity = _max_len_warning_severity(new_max_len, new_util)
        warnings.append(
            _build_warning(
                "M2.1",
                summary="max_model_len increased into a higher memory-risk range",
                reason="Large context jumps often drive KV-cache allocation failures.",
                evidence=tuple(
                    item
                    for item in (
                        f"max_model_len: {old_max_len} -> {new_max_len}",
                        f"gpu_memory_utilization: {new_util}" if new_util is not None else None,
                    )
                    if item is not None
                ),
                severity=severity,
            )
        )

    if (
        old_util is not None
        and new_util is not None
        and new_util - old_util >= MAJOR_UTILIZATION_INCREASE
    ):
        severity = "HIGH" if new_util >= VERY_HIGH_UTILIZATION else "MEDIUM"
        warnings.append(
            _build_warning(
                "M2.2",
                summary="gpu_memory_utilization increased into a narrower safety margin",
                reason="Higher utilization leaves less headroom for KV cache and warmup allocations.",
                evidence=(
                    f"gpu_memory_utilization: {old_util:.2f} -> {new_util:.2f}",
                ),
                severity=severity,
            )
        )

    if new_spec_enabled and not old_spec_enabled:
        severity = "HIGH" if _aggressive_memory_state(new_max_len, new_util) else "MEDIUM"
        evidence_items = []
        spec_key = "draft_model" if "draft_model" in new_params else "speculative_decoding"
        spec_value = new_params.get(spec_key, True)
        evidence_items.append(f"{spec_key}: {_format_evidence_value(spec_value)}")
        if new_util is not None:
            evidence_items.append(f"gpu_memory_utilization: {new_util:.2f}")
        if new_max_len is not None:
            evidence_items.append(f"max_model_len: {new_max_len}")
        warnings.append(
            _build_warning(
                "M2.3",
                summary="speculative decoding was newly enabled under memory-sensitive settings",
                reason="Draft/speculative decoding adds overhead beyond the base model memory budget.",
                evidence=tuple(evidence_items),
                severity=severity,
            )
        )

    if new_v1 and not old_v1:
        severity = "HIGH" if _aggressive_memory_state(new_max_len, new_util) else "MEDIUM"
        evidence_items = ["VLLM_USE_V1: false -> true"]
        if new_util is not None:
            evidence_items.append(f"gpu_memory_utilization: {new_util:.2f}")
        if old_max_len is not None and new_max_len is not None and new_max_len > old_max_len:
            evidence_items.append(f"max_model_len: {old_max_len} -> {new_max_len}")
        warnings.append(
            _build_warning(
                "M2.4",
                summary="V1 engine mode was enabled while memory settings are already aggressive",
                reason="Engine-mode shifts can change effective memory behavior and break prior configs.",
                evidence=tuple(evidence_items),
                severity=severity,
            )
        )

    return warnings


def evaluate_incompatible_combinations(
    old_params: dict[str, Any],
    new_params: dict[str, Any],
) -> list[RiskWarning]:
    """Evaluate compatibility and suspicion rules."""

    warnings: list[RiskWarning] = []

    old_quant = _normalize_quantization(old_params.get("quantization"))
    new_quant = _normalize_quantization(new_params.get("quantization"))
    old_version = _coerce_str(old_params.get("version"))
    new_version = _coerce_str(new_params.get("version"))

    old_tp = _coerce_int(old_params.get("tensor_parallel_size"), default=1)
    new_tp = _coerce_int(new_params.get("tensor_parallel_size"), default=1)
    tp_increased = new_tp > old_tp
    version_changed = (
        old_version is not None and new_version is not None and old_version != new_version
    )

    new_enforce_eager = _coerce_bool(new_params.get("enforce_eager"), default=False)
    old_spec_enabled = _speculative_decoding_enabled(old_params)
    new_spec_enabled = _speculative_decoding_enabled(new_params)

    new_dtype = _normalize_dtype(new_params.get("dtype"))
    new_max_len = _coerce_int(new_params.get("max_model_len"), default=None)
    new_util = _coerce_float(new_params.get("gpu_memory_utilization"), default=None)

    if new_quant in QUANTIZATION_MODES and old_quant != new_quant:
        severity: Severity = "HIGH" if tp_increased or version_changed else "MEDIUM"
        evidence_items = [f"quantization: {_display(old_quant)} -> {_display(new_quant)}"]
        if tp_increased:
            evidence_items.append(f"tensor_parallel_size: {old_tp} -> {new_tp}")
        if version_changed:
            evidence_items.append(f"version: {old_version} -> {new_version}")
        warnings.append(
            _build_warning(
                "C3.1",
                summary="quantization mode changed into a compatibility-sensitive path",
                reason="Quantization changes repeatedly correlate with loader/backend incompatibilities.",
                evidence=tuple(evidence_items),
                severity=severity,
            )
        )

    if new_quant == "awq" and new_dtype is not None and new_dtype not in AWQ_ALLOWED_DTYPES:
        old_dtype = _normalize_dtype(old_params.get("dtype"))
        if old_quant != new_quant or old_dtype != new_dtype:
            warnings.append(
                _build_warning(
                    "C3.2",
                    summary="AWQ configuration uses an unsupported dtype",
                    reason="The labeled set shows AWQ requires float16-compatible dtype settings.",
                    evidence=(
                        f"quantization: {_display(old_quant)} -> {_display(new_quant)}",
                        f"dtype: {_display(old_dtype)} -> {_display(new_dtype)}",
                    ),
                )
            )

    if new_quant == "bitsandbytes" and not new_enforce_eager:
        old_enforce_eager = _coerce_bool(old_params.get("enforce_eager"), default=False)
        if old_quant != new_quant or old_enforce_eager != new_enforce_eager or tp_increased:
            severity = "HIGH" if tp_increased else "MEDIUM"
            evidence_items = [
                f"quantization: {_display(old_quant)} -> {_display(new_quant)}",
                f"enforce_eager: {old_enforce_eager} -> {new_enforce_eager}",
            ]
            if tp_increased:
                evidence_items.append(f"tensor_parallel_size: {old_tp} -> {new_tp}")
            warnings.append(
                _build_warning(
                    "C3.3",
                    summary="bitsandbytes is enabled without eager mode",
                    reason="The labeled set shows bitsandbytes can be unstable without eager execution.",
                    evidence=tuple(evidence_items),
                    severity=severity,
                )
            )

    if new_spec_enabled and not old_spec_enabled and tp_increased and new_enforce_eager:
        severity = (
            "HIGH"
            if new_quant in QUANTIZATION_MODES or _aggressive_memory_state(new_max_len, new_util)
            else "MEDIUM"
        )
        evidence_items = [
            f"tensor_parallel_size: {old_tp} -> {new_tp}",
            f"enforce_eager: {new_enforce_eager}",
        ]
        if "draft_model" in new_params:
            evidence_items.append(f"draft_model: {_display(new_params.get('draft_model'))}")
        else:
            evidence_items.append("speculative_decoding: True")
        if new_quant in QUANTIZATION_MODES:
            evidence_items.append(f"quantization: {new_quant}")
        if new_util is not None:
            evidence_items.append(f"gpu_memory_utilization: {new_util:.2f}")
        if new_max_len is not None:
            evidence_items.append(f"max_model_len: {new_max_len}")
        warnings.append(
            _build_warning(
                "C3.4",
                summary="speculative decoding was enabled alongside TP and eager mode",
                reason="This combination appears in the labeled set as a compatibility-sensitive path.",
                evidence=tuple(evidence_items),
                severity=severity,
            )
        )

    return warnings


def _build_warning(
    rule_id: str,
    summary: str,
    reason: str,
    evidence: tuple[str, ...],
    severity: Severity | None = None,
) -> RiskWarning:
    """Create a runtime warning from the frozen rule metadata."""

    spec = RULE_SPEC_BY_ID[rule_id]
    return RiskWarning(
        rule_id=spec.rule_id,
        family=spec.family,
        severity=severity or spec.severity,
        summary=summary,
        reason=reason,
        evidence=evidence,
    )


def _coerce_int(value: Any, default: int | None) -> int | None:
    """Best-effort integer conversion for config/env values."""

    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return int(float(stripped))
        except ValueError:
            return default
    return default


def _coerce_float(value: Any, default: float | None) -> float | None:
    """Best-effort float conversion for config/env values."""

    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return float(stripped)
        except ValueError:
            return default
    return default


def _coerce_bool(value: Any, default: bool) -> bool:
    """Best-effort boolean conversion for config values."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _coerce_str(value: Any) -> str | None:
    """Normalize text-like environment metadata."""

    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value)


def _normalize_quantization(value: Any) -> str | None:
    """Normalize quantization labels to the supported vocabulary."""

    text = _coerce_str(value)
    if text is None:
        return None

    normalized = text.casefold().replace("-", "").replace("_", "")
    mapping = {
        "awq": "awq",
        "gptq": "gptq",
        "bitsandbytes": "bitsandbytes",
        "bnb": "bitsandbytes",
        "fp8": "fp8",
    }
    return mapping.get(normalized, text.casefold())


def _normalize_dtype(value: Any) -> str | None:
    """Normalize dtype strings for compatibility checks."""

    text = _coerce_str(value)
    if text is None:
        return None

    normalized = text.casefold()
    if normalized.startswith("torch."):
        normalized = normalized.removeprefix("torch.")
    return normalized


def _is_constrained_gpu(gpu_type: str | None) -> bool:
    """Detect a few older or tighter GPU families called out by the current ruleset."""

    if not gpu_type:
        return False
    normalized = gpu_type.casefold()
    return any(marker in normalized for marker in CONSTRAINED_GPU_MARKERS)


def _speculative_decoding_enabled(params: dict[str, Any]) -> bool:
    """Detect whether speculative decoding appears enabled in the config."""

    if _coerce_bool(params.get("speculative_decoding"), default=False):
        return True

    draft_model = params.get("draft_model")
    if draft_model is None:
        return False
    if isinstance(draft_model, str):
        return bool(draft_model.strip())
    return True


def _aggressive_memory_state(max_model_len: int | None, gpu_memory_utilization: float | None) -> bool:
    """Capture the high-risk memory states used by the current rule thresholds."""

    return (
        (gpu_memory_utilization is not None and gpu_memory_utilization >= HIGH_UTILIZATION)
        or (max_model_len is not None and max_model_len >= LONG_CONTEXT)
    )


def _max_len_warning_severity(
    new_max_model_len: int | None,
    new_gpu_memory_utilization: float | None,
) -> Severity:
    """Apply the M2.1 escalation thresholds."""

    if new_gpu_memory_utilization is not None and new_gpu_memory_utilization >= HIGH_UTILIZATION:
        return "HIGH"
    if new_max_model_len is not None and new_max_model_len >= VERY_LONG_CONTEXT:
        return "HIGH"
    return "MEDIUM"


def _format_evidence_value(value: Any) -> str:
    """Render compact evidence strings inside warning blocks."""

    if isinstance(value, str):
        return value
    return repr(value)


def _display(value: Any) -> str:
    """Render compact values in evidence strings, using <missing> for None."""

    if value is None:
        return "<missing>"
    return str(value)
