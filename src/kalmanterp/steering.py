"""Score steering vectors against the Kalman filter's exact response.

A difference-of-means "velocity direction" is built at one layer from the shared eval set:
the mean residual stream where the Kalman velocity estimate is high, minus where it is low,
scaled so one unit of the direction means one unit of velocity. Adding delta_v times this
direction at timestep t is the steering intervention. The Kalman filter's exact response to
the same change, its velocity estimate raised by delta_v at t and then filtering the same
measurements, gives the correct shift in every later prediction.

    kalmanterp-eval --analysis steering

Per model and layer:
  shift_ratio   size of the model's prediction shift over steps t..t+8 relative to the
                filter's (1 = right size)
  shift_cosine  agreement in direction and shape over those steps (1 = same shape)
  fidelity      1 - E||model shift - filter shift||^2 / E||filter shift||^2
A random direction of the same norm is the control.
"""
import torch
from . import pipeline as kp

H_AFTER = 8
T_RANGE = (24, 48)


@torch.no_grad()
def kf_predict_shifted(y, mask, q, r, t, delta):
    """Kalman next-measurement predictions with the posterior state at time t[i] shifted by
    delta[i] (n, 4) right after the update at t[i]."""
    dev = y.device
    f64 = dict(dtype=torch.float64, device=dev)
    n, T, _ = y.shape
    F, Q1, H = kp.cv_mats(dev)
    Q = q.to(**f64)[:, None, None] * Q1
    R = (r.to(**f64) ** 2)[:, None, None] * torch.eye(2, **f64)
    I4 = torch.eye(4, **f64)
    xh = torch.zeros(n, 4, **f64)
    P = torch.diag(torch.tensor(kp.P0_DIAG, **f64)).expand(n, 4, 4).clone()
    yd, m = y.to(**f64), mask.to(dev).bool()
    tt, dd = t.to(dev), delta.to(**f64)
    out = []
    for s in range(T):
        if s > 0:
            xh = xh @ F.T
            P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ torch.linalg.inv(S) * m[:, s, None, None]
        xh = xh + torch.einsum("nij,nj->ni", K, yd[:, s] - xh @ H.T)
        P = (I4 - K @ H) @ P
        xh = xh + dd * (tt == s)[:, None]
        out.append(xh @ F.T @ H.T)
    return torch.stack(out, 1).float()


@torch.no_grad()
def velocity_direction(model, layer, ev, axis=0, skip_t=4):
    """Difference of means between the top and bottom quarter of the Kalman velocity
    estimate, divided by the velocity gap, so one unit = one unit of velocity."""
    _, resid = model(kp.to_inputs(ev), return_resid=True)
    h = resid[layer + 1][:, skip_t:].reshape(-1, resid[0].shape[-1])
    v = ev["xh"][:, skip_t:, 2 + axis].reshape(-1)
    lo, hi = torch.quantile(v, 0.25), torch.quantile(v, 0.75)
    a, b = v <= lo, v >= hi
    return (h[b].mean(0) - h[a].mean(0)) / (v[b].mean() - v[a].mean())


@torch.no_grad()
def steer(model, x, layer, t, vec):
    """Model output with vec (n, D) added to the residual stream after block `layer` at t."""
    idx = torch.arange(x.shape[0], device=x.device)

    def hook(mod, inp, out):
        out = out.clone()
        out[idx, t] = out[idx, t] + vec
        return out
    h = model.blocks[layer].register_forward_hook(hook)
    try:
        return model(x)
    finally:
        h.remove()


@torch.no_grad()
def score_steering(model, layer, ev, delta_v=0.5, n=1024, seed=5):
    dev = ev["y"].device
    d = {k: v[:n] for k, v in ev.items()}
    T = d["y"].shape[1]
    t = torch.randint(T_RANGE[0], T_RANGE[1] + 1, (len(d["y"]),),
                      generator=torch.Generator().manual_seed(seed)).to(dev)
    x = kp.to_inputs(d)
    base = model(x) * kp.SCALE
    delta = torch.zeros(len(t), 4, device=dev); delta[:, 2] = delta_v
    kf_base = kp.kf_predict(d["y"], d["mask"], d["q"], d["r"])
    kf_shift = kf_predict_shifted(d["y"], d["mask"], d["q"], d["r"], t, delta) - kf_base
    idx = (t[:, None] + torch.arange(H_AFTER + 1, device=dev)[None]).clamp(max=T - 2)

    def window(z):
        return torch.gather(z, 1, idx[..., None].expand(-1, -1, 2))
    ref = window(kf_shift)
    res = {}
    direction = velocity_direction(model, layer, ev)
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = torch.randn(direction.shape, generator=g, device=dev)
    rnd = rnd / rnd.norm() * direction.norm()
    for name, vec in [("velocity_direction", direction), ("random_direction", rnd)]:
        out = steer(model, x, layer, t, (delta_v * vec)[None].expand(len(t), -1)) * kp.SCALE
        sh = window(out - base)
        res[name] = {
            "shift_ratio": float((sh * ref).sum() / (ref * ref).sum()),
            "shift_cosine": float(torch.nn.functional.cosine_similarity(sh.flatten(), ref.flatten(), dim=0)),
            "fidelity": float(1 - ((sh - ref) ** 2).sum() / (ref ** 2).sum())}
    return res


def run_steering(zoo, models=None, layers=(0, 1, 2, 3), verbose=True):
    out = {}
    for nm in models or zoo.names:
        out[nm] = {}
        for tag, untrained in [("trained", False), ("untrained", True)]:
            model = zoo.load(nm, untrained=untrained)
            for layer in layers:
                r = score_steering(model, layer, zoo.eval_set)
                out[nm][f"{tag}_L{layer}"] = r
                if verbose:
                    v, z = r["velocity_direction"], r["random_direction"]
                    print(f"{nm:<8} {tag:<9} L{layer}: velocity dir ratio {v['shift_ratio']:.3f} "
                          f"cos {v['shift_cosine']:.3f} fid {v['fidelity']:.3f} | random cos "
                          f"{z['shift_cosine']:.3f}", flush=True)
    return out
