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
def generate(n, T, gen, device, p_drop=0.2, r_range=(0.3, 3.0), q_range=(0.01, 0.2),
             q=None, r=None, mask=None):
    """Simulate n episodes and run the exact Kalman filter alongside.

    The true initial state is drawn from the prior the filter uses, and the filter
    knows each episode's q and r, so its estimates are the exact posterior.
    q, r (n,) and mask (n, T) can be given to fix them, e.g. to build counterfactual
    pairs that share noise levels and dropout pattern.
    """
    f64 = dict(dtype=torch.float64, device=device)
    rand = lambda *s: torch.rand(*s, generator=gen, **f64)
    randn = lambda *s: torch.randn(*s, generator=gen, **f64)
    loguni = lambda lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * rand(n))

    F, Q1, H = cv_mats(device)
    I4 = torch.eye(4, **f64)
    q_s, r_s = loguni(*q_range), loguni(*r_range)
    q = q_s if q is None else q.to(**f64)
    r = r_s if r is None else r.to(**f64)
    m_fix = None if mask is None else mask.to(device).bool()
    Q = q[:, None, None] * Q1
    Lq = torch.linalg.cholesky(Q + 1e-12 * I4)
    R = (r**2)[:, None, None] * torch.eye(2, **f64)
    p0 = torch.tensor(P0_DIAG, **f64)

    x = randn(n, 4) * p0.sqrt()
    xh = torch.zeros(n, 4, **f64)
    P = torch.diag(p0).expand(n, 4, 4).clone()
    keys = ["x", "y", "mask", "xh", "P", "K", "K_full", "pred_next", "S_next"]
    out = {k: [] for k in keys}
    for t in range(T):
        if t > 0:
            x = x @ F.T + torch.einsum("nij,nj->ni", Lq, randn(n, 4))
            xh = xh @ F.T
            P = F @ P @ F.T + Q
        y = x @ H.T + randn(n, 2) * r[:, None]
        m = (rand(n) >= p_drop) if m_fix is None else m_fix[:, t]   # same draw order as v0.1

        S = H @ P @ H.T + R
        K_full = P @ H.T @ torch.linalg.inv(S)            # gain if this step is observed
        K = K_full * m[:, None, None]
        xh = xh + torch.einsum("nij,nj->ni", K, y - xh @ H.T)
        P = (I4 - K @ H) @ P

        P_pred = F @ P @ F.T + Q
        for k, v in zip(keys, [x, y * m[:, None], m, xh, P, K, K_full,
                               xh @ F.T @ H.T, H @ P_pred @ H.T + R]):
            out[k].append(v)
    d = {k: torch.stack(v, 1).float() for k, v in out.items()}
    d["q"], d["r"] = q.float(), r.float()
    return d


@torch.no_grad()
def kf_predict(y, mask, q, r):
    """Exact Kalman filter next-measurement predictions for given measurements, dropout
    mask and per-episode q, r (the oracle). y (n,T,2), mask (n,T), q and r (n,).
    Returns (n, T, 2) predictions of y_{t+1} made at each t."""
    dev = y.device
    f64 = dict(dtype=torch.float64, device=dev)
    n, T, _ = y.shape
    F, Q1, H = cv_mats(dev)
    Q = q.to(**f64)[:, None, None] * Q1
    R = (r.to(**f64) ** 2)[:, None, None] * torch.eye(2, **f64)
    I4 = torch.eye(4, **f64)
    xh = torch.zeros(n, 4, **f64)
    P = torch.diag(torch.tensor(P0_DIAG, **f64)).expand(n, 4, 4).clone()
    yd, m = y.to(**f64), mask.to(dev).bool()
    out = []
    for t in range(T):
        if t > 0:
            xh = xh @ F.T
            P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ torch.linalg.inv(S) * m[:, t, None, None]
        xh = xh + torch.einsum("nij,nj->ni", K, yd[:, t] - xh @ H.T)
        P = (I4 - K @ H) @ P
        out.append(xh @ F.T @ H.T)
    return torch.stack(out, 1).float()


@torch.no_grad()
def bank_predict(d, nq=16, nr=16, q_range=(0.01, 0.2), r_range=(0.3, 3.0)):
    """Bayes-optimal next-measurement prediction when q and r are unknown.

    Static multiple-model filter (Magill): one Kalman filter per (q, r) grid point,
    grid at the centres of equal log-width bins so the uniform grid prior matches the
    log-uniform training prior. Each filter is weighted by the likelihood of the
    measurements it has seen; the prediction is the posterior-weighted mean.
    Returns predictions shaped like d["pred_next"]."""
    y, m = d["y"].double(), d["mask"].bool()
    n, T, _ = y.shape
    dev = y.device
    f64 = dict(dtype=torch.float64, device=dev)

    def centres(lo, hi, k):
        e = torch.linspace(math.log(lo), math.log(hi), k + 1, **f64)
        return torch.exp((e[:-1] + e[1:]) / 2)

    qs, rs = centres(*q_range, nq), centres(*r_range, nr)
    qg, rg = qs.repeat_interleave(nr), rs.repeat(nq)          # (G,)
    G = qg.numel()
    F, Q1, H = cv_mats(dev)
    Q = qg[:, None, None] * Q1                                  # (G,4,4)
    R = (rg**2)[:, None, None] * torch.eye(2, **f64)            # (G,2,2)
    I4 = torch.eye(4, **f64)
    p0 = torch.tensor(P0_DIAG, **f64)

    xh = torch.zeros(n, G, 4, **f64)
    P = torch.diag(p0).expand(n, G, 4, 4).clone()
    logw = torch.zeros(n, G, **f64)
    preds = []
    for t in range(T):
        if t > 0:
            xh = xh @ F.T
            P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        Sinv = torch.linalg.inv(S)
        innov = y[:, t, None, :] - xh @ H.T                     # (n,G,2)
        mt = m[:, t].double()
        ll = -0.5 * (torch.einsum("ngi,ngij,ngj->ng", innov, Sinv, innov)
                     + torch.logdet(S) + 2 * math.log(2 * math.pi))
        logw = logw + ll * mt[:, None]
        K = P @ H.T @ Sinv * mt[:, None, None, None]
        xh = xh + torch.einsum("ngij,ngj->ngi", K, innov)
        P = (I4 - K @ H) @ P
        w = torch.softmax(logw, -1)
        preds.append(torch.einsum("ng,ngi->ni", w, xh @ F.T @ H.T))
    return torch.stack(preds, 1).float()


def to_inputs(d):
    return torch.cat([d["y"] / SCALE, d["mask"].unsqueeze(-1)], -1)   # (n,T,3)

# ---------------------------------------------------------------- model

def rope(x, base=10000.0):
    """Rotary embedding on (B, H, T, dh)."""
    T, dh = x.shape[-2], x.shape[-1]
    half = dh // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, pos):
        super().__init__()
        self.h, self.dh, self.pos = h, d // h, pos
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.head_hook = None      # optional fn(z) -> z on per-head outputs (B,H,T,dh)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.pos == "rope":
            q, k = rope(q), rope(k)
        z = Fn.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.head_hook is not None:
            z = self.head_hook(z)
        return self.out_proj(z.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, h, pos, mlp=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, h, pos)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Tracker(nn.Module):
    def __init__(self, d_in=3, d=128, layers=4, heads=4, pos="none", d_out=2):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList([Block(d, heads, pos) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, d_out)

    def forward(self, x, return_resid=False):
        h = self.inp(x)
        resid = [h]
        for b in self.blocks:
            h = b(h)
            resid.append(h)
        out = self.head(self.lnf(h))
        return (out, resid) if return_resid else out


@torch.no_grad()
def run_with_head_cache(model, x):
    """Forward pass that returns (output, [z_layer0, z_layer1, ...]), z = (B,H,T,dh)."""
    cache = []
    def mk():
        def hook(z):
            cache.append(z.clone()); return z
        return hook
    for b in model.blocks:
        b.attn.head_hook = mk()
    try:
        out = model(x)
    finally:
        for b in model.blocks:
            b.attn.head_hook = None
    return out, cache


@torch.no_grad()
def run_with_head_patch(model, x, layer, head, src_z, t=None):
    """Forward pass with one head's output replaced by src_z[:, head] (from another run).
    t: timestep index or slice to patch; None patches every position."""
    tt = slice(None) if t is None else t
    def hook(z):
        z = z.clone(); z[:, head, tt] = src_z[:, head, tt]; return z
    model.blocks[layer].attn.head_hook = hook
    try:
        return model(x)
    finally:
        model.blocks[layer].attn.head_hook = None

# ---------------------------------------------------------------- train / eval

def next_obs_loss(pred, d):
    tgt = d["y"][:, 1:] / SCALE
    w = d["mask"][:, 1:].unsqueeze(-1)
    return ((pred[:, :-1] - tgt) ** 2 * w).sum() / (2 * w.sum())


@torch.no_grad()
def gap_to_kf(model, d, per_t=False, keep=None, bank=None):
    """Model next-measurement error vs the oracle KF's, on observed next steps.
    excess_pct = 0 means the model matches the oracle filter. The oracle knows q and r;
    the model must infer them in context, so early timesteps carry an irreducible gap."""
    model.eval()
    pred = model(to_inputs(d)) * SCALE
    model.train()
    y1, kf, m = d["y"][:, 1:], d["pred_next"][:, :-1], d["mask"][:, 1:].bool()
    if keep is not None:
        m = m & keep[:, None]
    se_kf = ((kf - y1) ** 2).sum(-1)
    se_m = ((pred[:, :-1] - y1) ** 2).sum(-1)
    res = dict(n_episodes=int(m.any(1).sum()),
               kf_mse=float(se_kf[m].mean()), model_mse=float(se_m[m].mean()))
    res["excess_pct"] = 100 * (res["model_mse"] / res["kf_mse"] - 1)
    if bank is not None:   # Bayes-optimal without knowing q, r: the real floor for the model
        se_b = ((bank[:, :-1] - y1) ** 2).sum(-1)
        res["bank_mse"] = float(se_b[m].mean())
        res["bank_excess_over_oracle_pct"] = 100 * (res["bank_mse"] / res["kf_mse"] - 1)
        res["model_excess_over_bank_pct"] = 100 * (res["model_mse"] / res["bank_mse"] - 1)
    if per_t:
        mf = m.float()
        kf_t = (se_kf * mf).sum(0) / mf.sum(0).clamp(min=1)
        m_t = (se_m * mf).sum(0) / mf.sum(0).clamp(min=1)
        res["excess_pct_by_t"] = (100 * (m_t / kf_t - 1)).tolist()   # index t = predicting y_{t+1}
        if bank is not None:
            b_t = (se_b * mf).sum(0) / mf.sum(0).clamp(min=1)
            res["model_excess_over_bank_pct_by_t"] = (100 * (m_t / b_t - 1)).tolist()
            res["bank_excess_over_oracle_pct_by_t"] = (100 * (b_t / kf_t - 1)).tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--p_drop", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pos", choices=["none", "rope"], default="none")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen_chunk", type=int, default=64,
                    help="batches simulated per generator call (speed only; data stay fresh)")
    ap.add_argument("--out", default="run1")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    egen = torch.Generator(device=device).manual_seed(10_000 + a.seed)   # same eval set per seed
    G = lambda n, T, **kw: generate(n, T, egen, device, **kw)

    model = Tracker(d=a.d, layers=a.layers, heads=a.heads, pos=a.pos).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    eval_set = G(a.n_eval, a.T, p_drop=a.p_drop)
    log, t0 = [], time.time()
    gnorms, chunk = [], None
    for step in range(a.steps):
        i = step % a.gen_chunk
        if i == 0:   # simulate gen_chunk fresh batches at once; keep only what training needs
            c = generate(a.batch * a.gen_chunk, a.T, gen, device, p_drop=a.p_drop)
            chunk = {"y": c["y"], "mask": c["mask"]}
            del c
        d = {k: v[i * a.batch:(i + 1) * a.batch] for k, v in chunk.items()}
        loss = next_obs_loss(model(to_inputs(d)), d)
        opt.zero_grad(set_to_none=True); loss.backward()
        gnorms.append(float(nn.utils.clip_grad_norm_(model.parameters(), a.clip)))
        opt.step(); sched.step()
        if step % max(1, a.steps // 40) == 0 or step == a.steps - 1:
            g = gap_to_kf(model, eval_set)
            g.update(step=step, loss=float(loss.detach()), sec=round(time.time() - t0, 1),
                     grad_norm_median=float(np.median(gnorms)),
                     clipped_frac=float(np.mean(np.array(gnorms) > a.clip)))
            gnorms = []
            log.append(g); print(json.dumps(g), flush=True)

    # Out-of-distribution evals. Length is tested twice: long_T2x mixes longer context
    # with larger coordinates (targets travel farther); long_T2x_inrange keeps only
    # episodes whose positions stay inside the range seen in training, which separates
    # length from scale (at the cost of favouring slower targets).
    lim = (eval_set["y"].abs() / SCALE).amax(dim=(0, 1, 2)).item()
    long = G(4 * a.n_eval, 2 * a.T, p_drop=a.p_drop)
    inrange = (long["y"].abs() / SCALE).amax(dim=(1, 2)) <= lim
    drop = G(a.n_eval, a.T, p_drop=0.5)
    b_eval, b_long, b_drop = bank_predict(eval_set), bank_predict(long), bank_predict(drop)
    ood = {
        "in_dist": gap_to_kf(model, eval_set, per_t=True, bank=b_eval),
        "long_T2x": gap_to_kf(model, long, per_t=True, bank=b_long),
        "long_T2x_inrange": gap_to_kf(model, long, per_t=True, keep=inrange, bank=b_long),
        "drop_0.5": gap_to_kf(model, drop, per_t=True, bank=b_drop),
        "noise_2to5x": gap_to_kf(model, G(a.n_eval, a.T, p_drop=a.p_drop, r_range=(6.0, 15.0)),
                                 per_t=True),
    }
    for k, v in ood.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if not kk.endswith("_by_t")}))

    torch.save({"state_dict": model.state_dict(), "config": vars(a)}, f"{a.out}/model.pt")
    eval_set["bank_pred_next"] = b_eval
    np.savez_compressed(f"{a.out}/eval_set.npz", **{k: v.cpu().numpy() for k, v in eval_set.items()})
    model.eval()
    with torch.no_grad():
        _, resid = model(to_inputs(eval_set), return_resid=True)
    np.savez_compressed(f"{a.out}/resid_eval.npz",
                        **{f"L{i}": r.cpu().numpy().astype(np.float16) for i, r in enumerate(resid)})
    with open(f"{a.out}/metrics.json", "w") as f:
        json.dump({"config": vars(a), "train_log": log, "ood": ood}, f, indent=1)
    print("saved to", a.out, flush=True)


if __name__ == "__main__":
    main()
