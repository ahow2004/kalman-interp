"""Interpretability analysis for trained kalmanterp models.

All models are evaluated on ONE shared held-out set (fixed seed), saved as
shared_eval.npz, so every probe, baseline and patching result lines up on the
same trajectories.

  kalmanterp-analyze --runs final/nope_s0 final/rope_s0 ... --out analysis

Outputs in --out:
  shared_eval.npz        shared held-out episodes with full KF and filter-bank ground truth
  probes.json            ridge-probe R^2 per model, layer and target, with controls
  fir.json               best fixed-window linear predictor vs filter bank and models
  patching.json          4x4 (layer x head) patching heatmaps per model
  probes.png, patching.png
"""
import argparse, json, os
import numpy as np
import torch
from . import pipeline as kp

# ---------------------------------------------------------------- helpers

def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1e-2):
    """Closed-form ridge with bias; returns held-out R^2 per target column."""
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr = torch.cat([Xtr, torch.ones(len(Xtr), 1, device=Xtr.device)], 1)
    Xte = torch.cat([Xte, torch.ones(len(Xte), 1, device=Xte.device)], 1)
    A = Xtr.T @ Xtr + lam * len(Xtr) * torch.eye(Xtr.shape[1], device=Xtr.device)
    W = torch.linalg.solve(A, Xtr.T @ Ytr)
    pred = Xte @ W
    ss_res = ((pred - Yte) ** 2).sum(0)
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).cpu().tolist()


def targets(ev):
    """Ground-truth quantities to probe for, each (n, T, k), with a per-step mask."""
    n, T = ev["mask"].shape
    P = ev["P"]
    logPdiag = torch.log(torch.diagonal(P, dim1=-2, dim2=-1).clamp(min=1e-9))
    return {
        "state_xh": (ev["xh"], torch.ones(n, T, dtype=torch.bool, device=P.device)),
        "log_cov_diag": (logPdiag, torch.ones(n, T, dtype=torch.bool, device=P.device)),
        # gain only where a measurement arrived, so the probe can't score by reading the flag
        # the four structurally non-zero gains: x-pos, y-pos, x-vel, y-vel
        "gain_K": (torch.stack([ev["K_full"][..., 0, 0], ev["K_full"][..., 1, 1],
                                ev["K_full"][..., 2, 0], ev["K_full"][..., 3, 1]], -1), ev["mask"].bool()),
    }


def load_model(run, dev):
    ck = torch.load(f"{run}/model.pt", map_location=dev)
    c = ck["config"]
    m = kp.Tracker(d=c["d"], layers=c["layers"], heads=c["heads"], pos=c["pos"]).to(dev)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, c


def untrained_like(c, dev, seed=123):
    torch.manual_seed(seed)
    return kp.Tracker(d=c["d"], layers=c["layers"], heads=c["heads"], pos=c["pos"]).to(dev).eval()

# ---------------------------------------------------------------- probes

@torch.no_grad()
def probe_model(model, ev, split, skip_t=4):
    """R^2 per layer for each target; held-out by episode. Skips the first few steps,
    where the prior dominates and every quantity is near-deterministic."""
    _, resid = model(kp.to_inputs(ev), return_resid=True)
    out = {}
    for name, (Y, valid) in targets(ev).items():
        valid = valid.clone(); valid[:, :skip_t] = False
        tr, te = valid.clone(), valid.clone()
        tr[split:] = False; te[:split] = False
        res = []
        for h in resid:
            res.append(ridge_r2(h[tr].float(), Y[tr].float(), h[te].float(), Y[te].float()))
        out[name] = res          # [layer][target column]
    return out


@torch.no_grad()
def position_baseline(ev, split, skip_t=4):
    """Controls: what the timestep alone (one-hot) predicts, and the dropout pattern
    alone (time since last measurement, one-hot) plus timestep."""
    n, T = ev["mask"].shape
    dev = ev["mask"].device
    onehot_t = torch.eye(T, device=dev)[None].expand(n, T, T)
    m = ev["mask"].bool()
    gap = torch.zeros(n, T, device=dev)
    run = torch.zeros(n, device=dev)
    for t in range(T):
        run = torch.where(m[:, t], torch.zeros_like(run), run + 1)
        gap[:, t] = run
    onehot_gap = torch.eye(T + 1, device=dev)[gap.long()]
    out = {}
    for feats_name, F in [("timestep", onehot_t), ("timestep+gap", torch.cat([onehot_t, onehot_gap], -1))]:
        out[feats_name] = {}
        for name, (Y, valid) in targets(ev).items():
            valid = valid.clone(); valid[:, :skip_t] = False
            tr, te = valid.clone(), valid.clone(); tr[split:] = False; te[:split] = False
            out[feats_name][name] = ridge_r2(F[tr].float(), Y[tr].float(), F[te].float(), Y[te].float())
    return out

# ---------------------------------------------------------------- FIR baseline

@torch.no_grad()
def fir_fit(W, dev, n_train=16384, T=64, seed=777, hold=False):
    """Best fixed-weight linear predictor of y_{t+1} from the last W inputs
    ([y*mask, mask] per step, zero-padded before t=0), fit by least squares on fresh data."""
    d = kp.generate(n_train, T, torch.Generator(device=dev).manual_seed(seed), dev)
    X, Y, M = fir_design(d, W, hold)
    A = X[M]; B = Y[M]
    # rank-revealing solve on CPU: long windows have zero-padded columns, which make the
    # CUDA least-squares driver return NaN
    coef = torch.linalg.lstsq(A.double().cpu(), B.double().cpu(), driver="gelsd").solution
    return coef.float().to(dev)


def hold_last(d):
    """Replace each missing measurement with the last observed one (0 before the first)."""
    y, m = d["y"].clone(), d["mask"].bool()
    for t in range(1, y.shape[1]):
        y[:, t] = torch.where(m[:, t, None], y[:, t], y[:, t - 1])
    return y


def fir_design(d, W, hold=False):
    y = hold_last(d) if hold else d["y"]
    x = torch.cat([y, d["mask"].unsqueeze(-1)], -1)               # raw units
    n, T, k = x.shape
    pad = torch.cat([torch.zeros(n, W - 1, k, device=x.device), x], 1)
    win = pad.unfold(1, W, 1)                       # (n, T, k, W)
    X = torch.cat([win.reshape(n, T, -1), torch.ones(n, T, 1, device=x.device)], -1)
    Y = torch.zeros(n, T, 2, device=x.device); Y[:, :-1] = d["y"][:, 1:]
    M = torch.zeros(n, T, dtype=torch.bool, device=x.device); M[:, :-1] = d["mask"][:, 1:].bool()
    return X[:, :, :], Y, M


def mse_on(pred, d):
    m = d["mask"][:, 1:].bool(); y1 = d["y"][:, 1:]
    return float((((pred[:, :-1] - y1) ** 2).sum(-1))[m].mean())

# ---------------------------------------------------------------- patching

@torch.no_grad()
def patching(model, ev, gap=(40, 43), read_t=42):
    """Corrupt = drop the measurements at gap[0]..gap[1]-1. For each (layer, head), copy the
    corrupted run's head output at those positions into the clean run, and measure how much
    of the clean->corrupt output change at read_t it reproduces (1 = all of it).
    Also reports how the model's own change compares with the Kalman filter's."""
    clean = kp.to_inputs(ev)
    corrupt = clean.clone(); corrupt[:, gap[0]:gap[1]] = 0
    out_c, _ = kp.run_with_head_cache(model, clean)
    out_x, zx = kp.run_with_head_cache(model, corrupt)
    delta = (out_x - out_c)[:, read_t]                               # model's own shift
    L, H = len(model.blocks), model.blocks[0].attn.h
    heat = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            p = kp.run_with_head_patch(model, clean, l, h, zx[l], t=slice(gap[0], gap[1]))
            dp = (p - out_c)[:, read_t]
            heat[l, h] = float((dp * delta).sum() / (delta * delta).sum().clamp(min=1e-12))
    # Kalman ground truth for the same corruption
    evx = {k: v.clone() for k, v in ev.items()}
    evx["y"][:, gap[0]:gap[1]] = 0; evx["mask"][:, gap[0]:gap[1]] = 0
    kf_c = kp.bank_predict(ev)[:, read_t]; kf_x = kp.bank_predict(evx)[:, read_t]
    kf_delta = (kf_x - kf_c) / kp.SCALE
    ratio = float((delta * kf_delta).sum() / (kf_delta * kf_delta).sum().clamp(min=1e-12))
    cos = float(torch.nn.functional.cosine_similarity(delta.flatten(), kf_delta.flatten(), dim=0))
    return heat.tolist(), dict(shift_vs_bayes_ratio=ratio, shift_vs_bayes_cosine=cos)

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n_eval", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--fir_n", type=int, default=16384)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    g = torch.Generator(device=dev).manual_seed(a.seed)
    ev = kp.generate(a.n_eval, 64, g, dev)
    ev["bank_pred_next"] = kp.bank_predict(ev)
    long = kp.generate(a.n_eval, 128, g, dev)
    drop = kp.generate(a.n_eval, 64, g, dev, p_drop=0.5)
    lim = (ev["y"].abs() / kp.SCALE).amax().item()
    inr = (long["y"].abs() / kp.SCALE).amax(dim=(1, 2)) <= lim
    long_in = {k: v[inr] for k, v in long.items()}
    np.savez_compressed(f"{a.out}/shared_eval.npz", **{k: v.cpu().numpy() for k, v in ev.items()})
    split = a.n_eval // 2

    # baselines
    bank = {"in_dist": mse_on(ev["bank_pred_next"], ev),
            "long_in": mse_on(kp.bank_predict(long_in), long_in),
            "drop_0.5": mse_on(kp.bank_predict(drop), drop)}
    sets = {"in_dist": ev, "long_in": long_in, "drop_0.5": drop}
    fir = {"bank_mse": bank}
    for hold in [False, True]:
        key = "windows_hold_last" if hold else "windows_zero_fill"
        fir[key] = {}
        for W in [4, 8, 16, 32, 64]:
            coef = fir_fit(W, dev, n_train=a.fir_n, hold=hold)
            r = {}
            for nm, d in sets.items():
                X, _, _ = fir_design(d, W, hold)
                r[nm] = 100 * (mse_on(X @ coef, d) / bank[nm] - 1)
            fir[key][W] = r
            print("FIR", key, W, {k: round(v, 1) for k, v in r.items()}, flush=True)

    probes = {"controls": position_baseline(ev, split), "models": {}}
    patch = {}
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        model, c = load_model(run, dev)
        with torch.no_grad():
            m_res = {nm: 100 * (mse_on(model(kp.to_inputs(d)) * kp.SCALE, d) / bank[nm] - 1)
                     for nm, d in sets.items()}
        fir.setdefault("models", {})[name] = m_res
        probes["models"][name] = {"trained": probe_model(model, ev, split),
                                  "untrained": probe_model(untrained_like(c, dev), ev, split)}
        heat, gt = patching(model, ev)
        patch[name] = {"heat": heat, **gt}
        print(name, "vs bank", {k: round(v, 1) for k, v in m_res.items()}, "| patch", gt, flush=True)

    # shuffled-label control on one model: same probe, targets permuted across episodes
    first = os.path.basename(a.runs[0].rstrip("/"))
    model, _ = load_model(a.runs[0], dev)
    perm = torch.randperm(a.n_eval, generator=torch.Generator(device=dev).manual_seed(1), device=dev)
    ev_shuf = dict(ev); ev_shuf.update({k: ev[k][perm] for k in ["xh", "P", "K_full"]})
    probes["controls"]["shuffled_labels_" + first] = probe_model(model, ev_shuf, split)

    for fn, obj in [("probes.json", probes), ("fir.json", fir), ("patching.json", patch)]:
        with open(f"{a.out}/{fn}", "w") as f:
            json.dump(obj, f, indent=1)

    # figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [os.path.basename(r.rstrip("/")) for r in a.runs]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    tcols = {"state_xh": "Kalman state estimate", "log_cov_diag": "Covariance (log diag)", "gain_K": "Kalman gain"}
    for ax, (t, title) in zip(axes, tcols.items()):
        for nm in names:
            r2 = [np.mean(x) for x in probes["models"][nm]["trained"][t]]
            ax.plot(range(len(r2)), r2, marker="o", lw=1.2, color="black" if nm.startswith("nope") else "0.6",
                    label=nm)
        base = np.mean(probes["controls"]["timestep+gap"][t])
        ax.axhline(base, ls="--", color="0.3", lw=1, label="timestep + gap only")
        unt = np.mean([np.mean(probes["models"][nm]["untrained"][t][-1]) for nm in names])
        ax.axhline(unt, ls=":", color="0.3", lw=1.2, label="untrained model (last layer)")
        ax.set_title(title, fontsize=10); ax.set_xlabel("Layer"); ax.set_ylim(-0.05, 1.02)
    axes[0].set_ylabel("Held-out R²"); axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{a.out}/probes.png", dpi=160)

    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.9), squeeze=False)
    for i, (ax, nm) in enumerate(zip(axes[0], names)):
        hm = np.array(patch[nm]["heat"])
        im = ax.imshow(np.abs(hm), cmap="Greys", vmin=0, vmax=0.5)
        for (r, c), v in np.ndenumerate(hm):
            ax.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.3 else "black")
        ax.set_title(nm, fontsize=9); ax.set_xlabel("Head")
        ax.set_xticks(range(hm.shape[1])); ax.set_yticks(range(hm.shape[0]))
        if i == 0:
            ax.set_ylabel("Layer")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8,
                 label="Share of dropout effect restored (shade = size, sign printed)")
    fig.savefig(f"{a.out}/patching.png", dpi=160, bbox_inches="tight")
    print("saved to", a.out, flush=True)


if __name__ == "__main__":
    main()
