# kalman-interp

## About

kalman-interp is a ground-truth benchmark for interpretability tools. It trains small transformers to track a moving target from noisy measurements, a problem where the Kalman filter gives the exact Bayes-optimal answer. At every timestep you know the true state estimate, its covariance and the Kalman gain, so you can check whether a probe, a patching result or a feature dictionary finds what is actually there.

The task is built so the answer key can't be faked. Measurements drop out at random, and measurement and process noise are drawn fresh for every episode. The filter's covariance and gain therefore depend on the data, and a probe can't score well just by reading the timestep. The model gets no noise parameters and has to infer them in context.

Status: early research code. Training, ground truth and head-level patching hooks are in place. Probe, baseline and patching analyses are being added.

## Installation

```bash
pip install kalmanterp
```

Or from source:

```bash
git clone https://github.com/ahow2004/kalman-interp.git
cd kalman-interp
pip install -e .
```

Match the PyTorch build to your GPU driver. On a CUDA 12.8 driver, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Quick Start

Smoke test, then train one model:

```bash
kalmanterp-train --steps 50 --out smoke
kalmanterp-train --pos none --seed 0 --out runs/nope_s0
```

From a clone of the repo, train the full sweep, with no positional embeddings (NoPE) and with RoPE at three seeds each, in parallel on one GPU:

```bash
./sweep.sh
```

Training prints how far the model's next-measurement prediction is from the optimal filter. `excess_pct` is the model's error over the filter's, so 0 means it matches the filter.

## The Task

- System: 2D constant-velocity target, state `[px, py, vx, vy]`, with noisy position measurements.
- Dropouts: each measurement goes missing with probability 0.2 (`--p_drop`). The model sees a zeroed measurement and a missing flag.
- Noise: measurement noise sd is drawn log-uniform in [0.3, 3.0] and process noise intensity in [0.01, 0.2], fresh for each episode.
- Answer key: an exact Kalman filter that knows each episode's noise levels, run alongside the simulation.
- Model: causal transformer, 4 layers, 4 heads, width 128. Measurements enter through a linear projection with no tokenization, and the model predicts the next measurement.

## Outputs

Each run writes to its `--out` folder:

| File | Contents |
| --- | --- |
| `model.pt` | Weights and training config |
| `eval_set.npz` | 512 held-out episodes with full ground truth: true state `x`, measurements `y`, `mask`, filter estimate `xh`, covariance `P`, gain `K` (zero on dropouts), `K_full` (gain if observed), next-measurement prediction `pred_next` and its covariance `S_next`, plus each episode's `q` and `r` |
| `resid_eval.npz` | Residual stream after the input projection and after every layer on the eval set (`L0` to `L4`, float16) |
| `metrics.json` | Training curve, excess error by timestep, and out-of-distribution results |

The out-of-distribution evals are double context length (`long_T2x`), double length restricted to coordinates seen in training (`long_T2x_inrange`), heavier dropout (`drop_0.5`) and measurement noise 2 to 5 times the training maximum (`noise_2to5x`).

## What You Can Do

Probe the residual stream for the filter's state estimate:

```python
import numpy as np

ev = np.load("runs/nope_s0/eval_set.npz")
rs = np.load("runs/nope_s0/resid_eval.npz")

X = rs["L2"].astype(np.float32).reshape(-1, rs["L2"].shape[-1])   # layer 2, every timestep
Y = ev["xh"].reshape(-1, 4)                                        # Kalman estimate [px, py, vx, vy]

Xb = np.hstack([X, np.ones((len(X), 1), np.float32)])
W = np.linalg.solve(Xb.T @ Xb + 1e-2 * np.eye(Xb.shape[1]), Xb.T @ Y)
r2 = 1 - ((Xb @ W - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
print(r2)
```

Use held-out data for real results. When probing the gain, fit only on observed timesteps (`mask == 1`), or use `K_full`, so the probe can't score by reading the dropout flag. Compare covariance probes against a baseline that sees only the timestep.

Patch one attention head from a run with a dropout gap into a clean run:

```python
import torch
import kalmanterp as kp

ck = torch.load("runs/nope_s0/model.pt")
cfg = ck["config"]
model = kp.Tracker(d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], pos=cfg["pos"])
model.load_state_dict(ck["state_dict"]); model.eval()

d = kp.generate(256, 64, torch.Generator().manual_seed(0), "cpu")
clean = kp.to_inputs(d)
corrupt = clean.clone(); corrupt[:, 40:43] = 0          # drop measurements at t = 40, 41, 42

out_clean, _ = kp.run_with_head_cache(model, clean)
_, z_corrupt = kp.run_with_head_cache(model, corrupt)    # per-head outputs, one per layer
patched = kp.run_with_head_patch(model, clean, layer=1, head=2, src_z=z_corrupt[1], t=42)
```

`run_with_head_cache` returns every head's output at every layer, shaped `(batch, heads, time, d_head)`. `run_with_head_patch` swaps one head's output in from another run at chosen timesteps.

## Related Work

- Akram and Vikalo, Transformers as Implicit State Estimators, TMLR 2026 (arXiv 2410.16546)
- Goel and Bartlett, Can a Transformer Represent a Kalman Filter?, 2024 (arXiv 2312.06937)
- Shai et al., Transformers Represent Belief State Geometry in Their Residual Stream, 2024
- HMM belief-state benchmark for transformer state-dynamics interpretability, 2026 (arXiv 2605.20824)
- Gupta, Arcuschin, Kwa and Garriga-Alonso, InterpBench, 2024 (arXiv 2407.14494)

## Author

Austin Howard. Questions and issues are welcome on this repo.

## License

MIT
