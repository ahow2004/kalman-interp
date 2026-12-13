# Changelog

## 0.3.2 (2026-12-13)

- `pip install kalmanterp` now includes the Hugging Face client, so `kalmanterp zoo` and `kalmanterp eval` work without extras.
- A missing optional library now prints a one-line install hint instead of a traceback, and the hints use quoting that works in the Windows command prompt.

## 0.3.1 (2026-12-13)

- Coast-mode DAS scoring (`--das_coast`): measurements are removed after the swap, so the counterfactual depends on position and velocity separately. Also reports fidelity for the swap step, the coasting steps and the implied velocity.
- Multi-position DAS swaps (`--das_window`).
- One `kalmanterp` command with `zoo`, `eval`, `train`, `analyze` and `version`, a banner, and score bars in reports.
- Logo, terminal demo and a results section in the README.
- `kalmanterp train` defaults now match the zoo recipe (40,000 steps, learning rate 1e-3).
- `scripts/train_zoo.sh` rebuilds the zoo; `scripts/run_tools.py` reproduces every tool score. Root-level run scripts and compatibility shims were removed.
- CPU tests and a test workflow.

## 0.3.0 (2026-12-13)

- Scoring for distributed alignment search (pyvene), TopK and L1 sparse autoencoders (SAELens), attribution-patching circuits, steering vectors, and an early-stopped MLP probe.
- Roadmap.

## 0.2.0 (2026-12-13)

- Model zoo on Hugging Face (`load_zoo`), the `Method` interface and `kalmanterp-eval`.
- Bayes-optimal filter bank as the reference for models that infer the noise levels.

## 0.1.0 (2026-12-13)

- Training pipeline with exact Kalman ground truth, probes, fixed-window baselines and head patching.
