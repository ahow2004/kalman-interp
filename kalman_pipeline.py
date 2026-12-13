"""
Kalman ground-truth interpretability benchmark: training pipeline.

2D constant-velocity tracking with random measurement dropouts, and measurement and
process noise sampled per episode, so the Kalman covariance P_t and gain K_t depend
on the data and can't be read off the timestep. The exact Kalman filter (oracle Q
and R) is the answer key. A small causal transformer with a linear input projection
is trained to predict the next measurement. Data is generated on the GPU.

  python kalman_pipeline.py --pos none --seed 0 --out runs/nope_s0
  python kalman_pipeline.py --pos rope --seed 1 --out runs/rope_s1
  python kalman_pipeline.py --steps 50 --out smoke                 # smoke test

Outputs in --out:
  model.pt        weights + config
  eval_set.npz    held-out episodes with full KF ground truth (x, y, mask, xh, P,
                  K (zero on dropouts), K_full (gain if observed), pred_next, S_next, q, r)
  resid_eval.npz  residual stream at every layer on eval_set (float16), keys L0..Ln
  metrics.json    training curve, excess error by timestep, OOD results

Head-level hooks for patching: see run_with_head_cache / run_with_head_patch.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

# ---------------------------------------------------------------- system

P0_DIAG = (100.0, 100.0, 1.0, 1.0)   # prior: pos sd 10, vel sd 1, mean 0
SCALE = 50.0                          # positions are divided by this for the network


def cv_mats(device, dt=1.0):
    F = torch.tensor([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
                     dtype=torch.float64, device=device)
    G = torch.tensor([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], dtype=torch.float64)
    Q1 = torch.kron(G, torch.eye(2, dtype=torch.float64)).to(device)  # order [px,py,vx,vy]
    H = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float64, device=device)
    return F, Q1, H


@torch.no_grad()
def generate(n, T, gen, device, p_drop=0.2, r_range=(0.3, 3.0), q_range=(0.01, 0.2)):
    """Simulate n episodes and run the exact Kalman filter alongside.

    The true initial state is drawn from the prior the filter uses, and the filter
    knows each episode's q and r, so its estimates are the exact posterior.
    """
    f64 = dict(dtype=torch.float64, device=device)
    rand = lambda *s: torch.rand(*s, generator=gen, **f64)
    randn = lambda *s: torch.randn(*s, generator=gen, **f64)
    loguni = lambda lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * rand(n))

    F, Q1, H = cv_mats(device)
    I4 = torch.eye(4, **f64)
    q, r = loguni(*q_range), loguni(*r_range)
    Q = q[:, None, None] * Q1
    Lq =
