# Results Summary

## Final Status

ConfigDiffGuard is complete as a small MVP research artifact after **Day 14**.

- Labeled issues: `36`
- Failure families: `3`
- Family counts: `memory_pressure_risk=17`, `incompatible_combination=11`, `resource_parallelism_mismatch=8`
- Severity distribution in the labeled set: `HIGH=29`, `MEDIUM=7`
- Implemented rule ids: `R1.1-R1.4`, `M2.1-M2.4`, `C3.1-C3.4`
- Representative evaluation status: `5/5` intended cases passed

## Final Demo Checks

The final repo was verified with:

- `python3 -m py_compile src/*.py`
- `python3 src/main.py --old examples/old.yaml --new examples/new.yaml --env examples/env.json`
- `python3 src/main.py --old examples/old2.json --new examples/new2.json`
- `python3 src/main.py --old examples/resource_old.yaml --new examples/resource_new.yaml`
- `python3 src/main.py --old examples/awq_old.yaml --new examples/awq_new.yaml`
- `python3 src/main.py --old examples/bnb_old.yaml --new examples/bnb_new.yaml`
- `python3 src/evaluate_examples.py`

Observed end-to-end behavior:

- the full YAML example reports `HIGH` risk with warnings across all 3 families
- the JSON example reports the intended version/V1 memory-risk pattern
- the focused resource example triggers `R1.3`
- the focused AWQ example triggers `C3.1` and `C3.2`
- the focused bitsandbytes example triggers `C3.1` and `C3.3`

## Label Sanity Check

The final dataset pass confirmed:

- `36` labeled rows in [`data/labeled_issues.csv`](../data/labeled_issues.csv)
- no drift from the frozen family split of `17/11/8`
- all current labels use the intended severity vocabulary of `HIGH` and `MEDIUM`
- the implemented warning families still match the main clusters found in the labeled issue set

## What The MVP Catches Well

- risky tensor/pipeline parallelism increases, especially when environment metadata is available
- memory-pressure changes such as large context jumps and aggressive utilization increases
- quantization-sensitive and execution-mode-sensitive combinations
- representative grounded failure patterns from the labeled issue sample

## What It Still Does Not Do

- evaluate every labeled issue end-to-end as a benchmark
- estimate false-positive or false-negative rates
- auto-fix configs or suggest exact safe replacement values
- reason about every vLLM runtime bug outside the chosen config-sensitive scope

## Packaging Outputs

The final presentation assets now live in:

- [`README.md`](../README.md)
- [`results/project_assets.md`](./project_assets.md)
- [`results/workshop_note.md`](./workshop_note.md)
