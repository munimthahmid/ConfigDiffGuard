# Project Assets

## Final Project Title

**ConfigDiffGuard**

Lightweight detector for risky vLLM configuration diffs grounded in real failure patterns.

## One-Line Pitch

Built a CLI that compares old and new vLLM configs, detects risky changes using patterns mined from real GitHub failures, and explains why a deployment should be blocked or reviewed.

## Resume Bullets

- Built `ConfigDiffGuard`, a Python CLI that compares old/new vLLM YAML or JSON configs and flags deployment-risk changes across resource, memory, and compatibility failure families.
- Curated and labeled 36 real vLLM GitHub issues, derived 3 recurring failure-pattern families, and translated them into explainable warning rules with representative example-based evaluation.

## Professor Outreach Paragraph

I built a small systems-reliability project called ConfigDiffGuard that studies configuration-sensitive failures in vLLM. I manually labeled 36 real issue reports, clustered them into three recurring failure families, and implemented a CLI that compares an old config against a new one to flag risky changes before deployment. The tool is intentionally lightweight and explainable: it focuses on grounded warning rules for tensor/pipeline parallelism, memory pressure, and quantization or execution-mode incompatibilities, then produces a concise risk report with supporting evidence.

## Short Interview Summary

This project is a compact example of turning messy real-world failure reports into a usable engineering artifact. The key contribution is not a complex model; it is the workflow of collecting evidence, extracting stable patterns, defining a focused rule set, and building a tool that surfaces risky config diffs in a way an operator can understand quickly.
