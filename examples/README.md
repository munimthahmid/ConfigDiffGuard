# Examples

- `old.yaml` / `new.yaml`: YAML pair that now triggers all three warning families
- `old2.json` / `new2.json`: JSON pair that exercises V1/memory-risk behavior
- `resource_old.yaml` / `resource_new.yaml`: focused pipeline-parallel mismatch case
- `awq_old.yaml` / `awq_new.yaml`: focused AWQ dtype incompatibility case
- `bnb_old.yaml` / `bnb_new.yaml`: focused bitsandbytes-without-eager case
- `env.json`: sample environment metadata that triggers a tensor-parallel warning
- `evaluation_cases.json`: manifest used by `python src/evaluate_examples.py`
