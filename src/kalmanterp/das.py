"""Score distributed alignment search (DAS, via Stanford's pyvene) against exact Kalman
counterfactuals.

The test: take two episodes that share noise levels and dropout pattern, so their Kalman
covariance and gains are identical and only the state differs. Swap a learned subspace of
the residual stream at one layer and one timestep t from the source run into the base run.
If the subspace carries the filter's state, the model should then behave like the Kalman
filter run on the source's measurements up to t and the base's measurements after t,
which we can compute exactly.

    kalmanterp-eval --analysis das                      # every zoo model, layers 0-3, k = 4
    kalmanterp-eval --analysis das --models nope_s0 --das_k 2 4 8

Fidelity = 1 - E||patched - cf||^2 / E||unpatched - cf||^2 over the swap step and the
following steps: 1 means the swap produces the exact counterfactual, 0 means no better than
not intervening.

Coast mode (`coast=True`) removes the measurements for the H_AFTER steps after the swap in
both runs. The filter then extrapolates p + h v from its state at t, so the counterfactual
depends on position and velocity separately, not only on the one-step prediction p + v.
Fidelity is then also reported for the swap step alone, for the coasting steps alone, and
for the velocity implied by the coasting predictions. Reported for the learned k-dim subspace, a random k-dim subspace, the full
residual stream (the most a single-position swap can do), and the same DAS on an untrained
model. `state_r2` is how well the learned subspace's coordinates linearly encode the Kalman
state estimate.
"""
import types
import numpy as np
import torch
from . import pipeline as kp

H_AFTER = 8          # score the swap step and this many steps after it
T_RANGE = (24, 48)   # swap timestep drawn from this range


def _pyvene():
    try:
        import pyvene as pv
    except ImportError as e:
        raise ImportError("DAS needs pyvene: pip install \"kalmanterp[das]\"") from e
    return pv


def make_pairs(n, T, seed, device, coast=False):
    """Base and source episodes sharing q, r and dropout mask, a swap time per pair, and the
    exact Kalman counterfactual predictions. With coast=True the H_AFTER measurements after
    the swap are removed from both episodes."""
    g = torch.Generator(device=device).manual_seed(seed)
    base = kp.generate(n, T, g, device)
    src = kp.generate(n, T, g, device, q=base["q"], r=base["r"], mask=base["mask"])
    t = torch.randint(T_RANGE[0], T_RANGE[1] + 1, (n,), generator=torch.Generator().manual_seed(seed + 1))
    tt = t.to(device)[:, None]
    ar = torch.arange(T, device=device)[None]
    if coast:
        keep = ~((ar > tt) & (ar <= tt + H_AFTER))
        for d in (base, src):
            d["mask"] = d["mask"] * keep.to(d["mask"].dtype)
            d["y"] = d["y"] * d["mask"][..., None].to(d["y"].dtype)
    y_mix = torch.where((ar <= tt)[..., None], src["y"], base["y"])
    cf = kp.kf_predict(y_mix, base["mask"], base["q"], base["r"])
    return base, src, t, cf


def _window(t, T):
    idx = t[:, None] + torch.arange(H_AFTER + 1)[None]
    return idx.clamp(max=T - 2)            # last step has no next measurement to predict


def _gather(out, idx):
    return torch.gather(out, 1, idx.to(out.device)[..., None].expand(-1, -1, out.shape[-1]))


def _prep(model, pv):
    for p in model.parameters():
        p.requires_grad_(False)
    model.config = types.SimpleNamespace(model_type="kalmanterp")
    model.device = next(model.parameters()).device
    pv.type_to_dimension_mapping[type(model)] = {}
    return model


def _intervenable(model, layer, intervention, pv, window=1):
    cfg = pv.IntervenableConfig(representations=[{
        "component": f"blocks[{layer}].output", "unit": "pos",
        "max_number_of_units": window, "intervention": intervention}])
    iv = pv.IntervenableModel(cfg, model)
    iv.disable_model_gradients()
    return iv


def _run(iv, xb, xs, t, window=1):
    loc = [[list(range(int(v) - window + 1, int(v) + 1)) for v in t]]
    _, out = iv({"x": xb}, [{"x": xs}], unit_locations={"sources->base": (loc, loc)})
    return out


def _fid(p, b, c):
    return float(1 - ((p - c) ** 2).sum() / ((b - c) ** 2).sum().clamp(min=1e-9))


def _fidelity(patched, plain, cf, t, T):
    idx = _window(t, T)
    p, b, c = (_gather(z, idx) for z in (patched * kp.SCALE, plain * kp.SCALE, cf))
    return _fid(p, b, c)


def _fidelity_parts(patched, plain, cf, t, T):
    """Swap step alone, coasting steps alone, and the coasting velocity (slope of the
    predictions over the window)."""
    idx = _window(t, T)
    p, b, c = (_gather(z, idx) for z in (patched * kp.SCALE, plain * kp.SCALE, cf))
    vel = lambda z: (z[:, -1] - z[:, 0]) / (z.shape[1] - 1)
    return {"step0": _fid(p[:, :1], b[:, :1], c[:, :1]),
            "coast": _fid(p[:, 1:], b[:, 1:], c[:, 1:]),
            "velocity": _fid(vel(p), vel(b), vel(c))}


def das_layer(model, layer, k, train, test, epochs=6, batch=256, lr=1e-2, seed=0, parts=False, window=1):
    """Train a k-dim DAS subspace at one layer; return test metrics. window > 1 swaps the
    same subspace at the last `window` positions up to and including the swap step."""
    pv = _pyvene()
    model = _prep(model, pv)
    D = model.inp.out_features
    T = train[0]["y"].shape[1]
    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    das = pv.LowRankRotatedSpaceIntervention(embed_dim=D, low_rank_dimension=k, keep_last_dim=True).to(dev)
    rnd = pv.LowRankRotatedSpaceIntervention(embed_dim=D, low_rank_dimension=k, keep_last_dim=True).to(dev)   # untrained control
    iv = _intervenable(model, layer, das, pv, window)
    params = [p for p in iv.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    (bt, st, tt, ct) = train
    xb_all, xs_all = kp.to_inputs(bt), kp.to_inputs(st)
    n = xb_all.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            out = _run(iv, xb_all[j], xs_all[j], tt[j], window)
            idx = _window(tt[j], T)
            loss = ((_gather(out * kp.SCALE, idx) - _gather(ct[j], idx)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    (bv, sv, tv, cv) = test
    xb, xs = kp.to_inputs(bv), kp.to_inputs(sv)
    with torch.no_grad():
        plain = model(xb)
        outs = {"das": _run(iv, xb, xs, tv, window),
                "random_subspace": _run(_intervenable(model, layer, rnd, pv, window), xb, xs, tv, window),
                "full_swap": _run(_intervenable(model, layer, pv.VanillaIntervention(embed_dim=D, keep_last_dim=True).to(dev), pv, window),
                                  xb, xs, tv, window)}
        res = {"layer": layer, "k": k, "window": window}
        for nm, o in outs.items():
            res[f"fidelity_{nm}"] = _fidelity(o, plain, cv, tv, T)
            if parts:
                for part, v in _fidelity_parts(o, plain, cv, tv, T).items():
                    res[f"fidelity_{nm}_{part}"] = v
        # does the learned subspace encode the Kalman state? project the base residual at t
        _, resid = model(xb, return_resid=True)
        h = resid[layer + 1][torch.arange(len(tv)), tv.to(xb.device)]
        R = das.rotate_layer.weight                     # (D, k) orthonormal columns
        z = (h @ R).float()
        y = bv["xh"][torch.arange(len(tv)), tv.to(xb.device)].float()
        half = len(z) // 2
        Zt = torch.cat([z[:half], torch.ones(half, 1, device=z.device)], 1)
        Zv = torch.cat([z[half:], torch.ones(len(z) - half, 1, device=z.device)], 1)
        W = torch.linalg.lstsq(Zt, y[:half]).solution
        pred = Zv @ W
        r2 = 1 - ((pred - y[half:]) ** 2).sum(0) / ((y[half:] - y[half:].mean(0)) ** 2).sum(0)
        res["state_r2"] = float(r2.mean())
        res["position_r2"] = float(r2[:2].mean())
        res["velocity_r2"] = float(r2[2:].mean())
        # the model's own output: the Kalman one-step prediction p + v
        yp = bv["pred_next"][torch.arange(len(tv)), tv.to(xb.device)].float()
        Wp = torch.linalg.lstsq(Zt, yp[:half]).solution
        rp = 1 - ((Zv @ Wp - yp[half:]) ** 2).sum(0) / ((yp[half:] - yp[half:].mean(0)) ** 2).sum(0)
        res["prediction_r2"] = float(rp.mean())
    return res


def run_das(zoo, models=None, layers=(0, 1, 2, 3), ks=(4,), n_train=4096, n_test=1024,
            epochs=6, include_untrained=True, verbose=True, coast=False, windows=(1,)):
    """DAS sweep over models, layers and subspace sizes, with an untrained-model control.
    coast=True scores multi-step extrapolation, which needs position and velocity."""
    dev = zoo.device
    T = int(zoo.eval_set["y"].shape[1])
    train = make_pairs(n_train, T, 1001, dev, coast=coast)
    test = make_pairs(n_test, T, 2002, dev, coast=coast)
    out = {}
    for nm in models or zoo.names:
        rows = []
        for tag, untrained in [("trained", False)] + ([("untrained", True)] if include_untrained else []):
            for layer in layers:
              for w in windows:
                for k in ks:
                    r = das_layer(zoo.load(nm, untrained=untrained), layer, k, train, test, epochs=epochs,
                                  parts=coast, window=w)
                    r["model"] = tag
                    rows.append(r)
                    if verbose:
                        print(f"{nm:<8} {tag:<9} layer {layer} w={w} k={k}: DAS {r['fidelity_das']:.3f} | "
                              f"random {r['fidelity_random_subspace']:.3f} | full swap {r['fidelity_full_swap']:.3f} | "
                              f"R² pos {r['position_r2']:.2f} vel {r['velocity_r2']:.2f} pred {r['prediction_r2']:.2f}"
                              + (f" | coast: DAS {r['fidelity_das_coast']:.3f} full {r['fidelity_full_swap_coast']:.3f}"
                                 f" vel DAS {r['fidelity_das_velocity']:.3f} full {r['fidelity_full_swap_velocity']:.3f}"
                                 if coast else ""), flush=True)
        out[nm] = rows
    return out
