# ConfigDiffGuard

ConfigDiffGuard is a lightweight CLI that compares an old vLLM config against a new one and flags risky changes using warning rules grounded in real vLLM GitHub issue patterns.

## Status

ConfigDiffGuard is complete and ready to use as a focused research project.

- 36 manually labeled configuration-related vLLM issues
- 3 frozen failure-pattern families
- YAML/JSON parser plus tracked-parameter diffing
- 3 implemented warning families with severity scoring
- representative examples and evaluation cases
- polished README, project framing assets, and workshop-note starter

## Problem

Serving systems like vLLM are often configured through a small set of high-impact parameters: tensor parallelism, context length, memory-utilization targets, quantization mode, and execution-mode toggles. Small changes in those settings can move a deployment from stable to broken even when the rest of the stack is unchanged.

ConfigDiffGuard focuses on a narrow question:

> Can we catch risky vLLM config changes before deployment by learning from recurring failure patterns in real issue reports?

## Why Config Diffs Matter

Operators rarely rewrite an entire serving stack at once. More often they:

- increase `tensor_parallel_size`
- raise `max_model_len`
- push `gpu_memory_utilization`
- switch quantization mode
- enable a new runtime path such as speculative decoding or `VLLM_USE_V1`

Those changes look small in a config diff, but they frequently map to startup crashes, KV-cache failures, incompatibility bugs, or degraded runtime behavior. This project turns that observation into an explainable pre-deployment check.

## Dataset Overview

The dataset is a manually curated sample of vLLM GitHub issues tied to configuration-sensitive failures.

- Source: vLLM issue tracker
- Size: 36 labeled issues
- Fields: issue id, title, URL, related params, symptom, suspected root cause, failure pattern, severity, notes
- Sanity-checked final counts: 17 memory cases, 11 compatibility cases, 8 resource/parallelism cases
- Severity distribution in the labeled sample: 29 `HIGH`, 7 `MEDIUM`

Primary files:

- [`data/labeled_issues.csv`](data/labeled_issues.csv)
- [`data/failure_patterns.md`](data/failure_patterns.md)
- [`data/raw_issue_list.md`](data/raw_issue_list.md)
- [`rules.md`](rules.md)

## Top Failure Patterns

| Family | Labeled issues | What changed in the failures | Current checks |
|---|---:|---|---|
| Memory pressure risk | 17 | Long context, higher memory utilization, speculative decoding, version/engine shifts | `M2.1` to `M2.4` |
| Suspicious / incompatible combinations | 11 | Quantization changes, AWQ dtype mismatch, bitsandbytes execution-mode issues | `C3.1` to `C3.4` |
| Resource / parallelism mismatch | 8 | Tensor/pipeline parallelism exceeding environment or runtime limits | `R1.1` to `R1.4` |

## Tool Design

The tool is intentionally small and explainable.

1. Parse two YAML/JSON configs and extract only tracked parameters such as `tensor_parallel_size`, `max_model_len`, `gpu_memory_utilization`, `quantization`, `dtype`, and `enforce_eager`.
2. Diff those tracked parameters to find the concrete config changes.
3. Run the frozen rule set from [`rules.md`](rules.md) across three warning families.
4. Score and render the warnings as a short deployment-risk report.

Implementation entry points:

- [`src/parser.py`](src/parser.py)
- [`src/diff.py`](src/diff.py)
- [`src/rules.py`](src/rules.py)
- [`src/scorer.py`](src/scorer.py)
- [`src/main.py`](src/main.py)
- [`src/evaluate_examples.py`](src/evaluate_examples.py)

## Usage

Compare two YAML configs:

```bash
python src/main.py --old examples/old.yaml --new examples/new.yaml
```

Compare two JSON configs:

```bash
python src/main.py --old examples/old2.json --new examples/new2.json
```

Add environment metadata for hardware-aware checks:

```bash
python src/main.py --old examples/old.yaml --new examples/new.yaml --env examples/env.json
```

Hide the raw diff and show only the scored warning report:

```bash
python src/main.py --old examples/old.yaml --new examples/new.yaml --env examples/env.json --hide-diff
```

Evaluate the representative example suite:

```bash
python src/evaluate_examples.py
```

## Representative Examples

The repo includes both broad and focused config pairs in [`examples/`](examples/README.md).

| Example | Purpose | Expected outcome |
|---|---|---|
| `old.yaml` -> `new.yaml` | Full-stack risky upgrade | All 3 warning families fire |
| `old2.json` -> `new2.json` | Version/V1 memory regression | Resource + memory warnings |
| `resource_old.yaml` -> `resource_new.yaml` | Pipeline-parallel limit breach | `R1.3` |
| `awq_old.yaml` -> `awq_new.yaml` | AWQ dtype incompatibility | `C3.1`, `C3.2` |
| `bnb_old.yaml` -> `bnb_new.yaml` | bitsandbytes without eager mode | `C3.1`, `C3.3` |

## Evaluation Snapshot

The representative evaluation suite currently reports **`5/5` passing cases** for the intended rules and families.

- Detailed summary: [`results/summary.md`](results/summary.md)
- Evaluation manifest: [`examples/evaluation_cases.json`](examples/evaluation_cases.json)
- Evaluation script: [`src/evaluate_examples.py`](src/evaluate_examples.py)

This is representative-case validation, not a benchmark across the full labeled dataset.

## Repository Structure

```text
configdiffguard/
├── data/
├── examples/
├── results/
├── src/
├── README.md
├── rules.md
└── requirements.txt
```

## Limitations

- The rules are heuristic and grounded in a manually curated issue sample, not a full formal verifier.
- The evaluation currently covers representative cases rather than all 36 labeled issues.
- Severity scoring is intentionally simple and not empirically calibrated.
- The tool flags risk but does not auto-fix configs or guarantee runtime success.
- The project is scoped to vLLM configuration-related failures, not every serving bug.

## Project Assets

- Final results summary: [`results/summary.md`](results/summary.md)
- Resume and outreach framing: [`results/project_assets.md`](results/project_assets.md)
- Workshop-style note starter: [`results/workshop_note.md`](results/workshop_note.md)

## Final State

ConfigDiffGuard now stands as a shareable research artifact: a small, grounded, explainable detector for risky vLLM config diffs, backed by a labeled issue set, implemented rule families, example evaluations, and polished presentation assets.
