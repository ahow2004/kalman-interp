"""Score attribution patching (AtP) for circuit discovery.

The behavior: how the model's prediction changes when three measurements drop out. AtP
estimates each attention head's share of that change from one forward and one backward
pass (gradient times activation difference). Two checks:

  1. Agreement with real activation patching on the same corruption (Spearman rank
     correlation over the 16 heads, and overlap of the top 4).
  2. Circuit faithfulness: keep only the top-k heads by AtP score and replace every other
     head with its mean output. Faithfulness = how much of the full model's response to the
     dropout gap the circuit alone reproduces (1 = all of it), and the same against the
     Bayes-optimal filter's response. Compared with the top-k heads by real patching and k
     random heads. Overall tracking error with the circuit alone is reported as well.

    kalmanterp-eval --analysis circuits

Node-level (per head) attribution patching. Edge-level EAP is on the roadmap.
"""
import numpy as np
import torch
from . import pipeline as kp
from .analysis import patching

GAP, READ_T = (40, 43), 42


def _cache_with_grad(model, x, read_t, direction):
    zs = []

    def mk():
        def hook(z):
            z.retain_grad(); zs.append(z); return z
        return hook
    x = x.clone().requires_grad_(True)     # so head outputs carry gradients with frozen weights
    for b in model.blocks:
        b.attn.head_hook = mk()
    try:
        out = model(x)
        metric = (out[:, read_t] * direction).sum()
        metric.backward()
    finally:
        for b in model.blocks:
            b.attn.head_hook = None
    return out.detach(), zs


def atp_scores(model, ev):
    clean = kp.to_inputs(ev)
    corrupt = clean.clone(); corrupt[:, GAP[0]:GAP[1]] = 0
    with torch.no_grad():
        out_c = model(clean); out_x, zx = kp.run_with_head_cache(model, corrupt)
    direction = (out_x - out_c)[:, READ_T].detach()
    for p in model.parameters():
        p.requires_grad_(False)
    _, zc = _cache_with_grad(model, clean, READ_T, direction)
    total = float((direction * direction).sum())
    L, H = len(zc), zc[0].shape[1]
    s = np.zeros((L, H))
    for l in range(L):
        diff = (zx[l] - zc[l].detach())[:, :, GAP[0]:GAP[1]]
        g = zc[l].grad[:, :, GAP[0]:GAP[1]]
        s[l] = ((diff * g).sum(dim=(0, 2, 3)) / total).cpu().numpy()
    return s


@torch.no_grad()
def _run_kept(model, x, keep, means):
    keep = set(keep)

    def mk(l):
        def hook(z):
            z = z.clone()
            for h in range(z.shape[1]):
                if (l, h) not in keep:
                    z[:, h] = means[l][:, h]
            return z
        return hook
    for l, b in enumerate(model.blocks):
        b.attn.head_hook = mk(l)
    try:
        return model(x)
    finally:
        for b in model.blocks:
            b.attn.head_hook = None


@torch.no_grad()
def circuit_scores(model, ev, keep, bank_mse, ref):
    """Run with only `keep` heads intact (others mean-ablated). Returns faithfulness to the
    full model's gap response, to the Bayes-optimal response, and excess tracking error."""
    clean = kp.to_inputs(ev)
    corrupt = clean.clone(); corrupt[:, GAP[0]:GAP[1]] = 0
    _, zs = kp.run_with_head_cache(model, clean)
    means = [z.mean(0, keepdim=True) for z in zs]
    out_c = _run_kept(model, clean, keep, means)
    out_x = _run_kept(model, corrupt, keep, means)
    d = (out_x - out_c)[:, READ_T]

    def faith(target):
        return float(1 - ((d - target) ** 2).sum() / (target ** 2).sum().clamp(min=1e-12))
    pred = out_c * kp.SCALE
    m = ev["mask"][:, 1:].bool(); y1 = ev["y"][:, 1:]
    mse = float(((pred[:, :-1] - y1) ** 2).sum(-1)[m].mean())
    return {"faithfulness_to_model": faith(ref["model"]), "faithfulness_to_bayes": faith(ref["bayes"]),
            "tracking_excess_pct": 100 * (mse / bank_mse - 1)}


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run_circuits(zoo, models=None, ks=(2, 4, 8, 12), seed=0, verbose=True):
    ev = zoo.eval_set
    m = ev["mask"][:, 1:].bool(); y1 = ev["y"][:, 1:]
    bank_mse = float(((ev["bank_pred_next"][:, :-1] - y1) ** 2).sum(-1)[m].mean())
    rng = np.random.default_rng(seed)
    out = {}
    for nm in models or zoo.names:
        model = zoo.load(nm)
        atp = atp_scores(model, ev)
        true_heat, _ = patching(model, ev)
        true = np.array(true_heat)
        L, H = atp.shape
        heads = [(l, h) for l in range(L) for h in range(H)]
        order_atp = [heads[i] for i in np.argsort(-np.abs(atp).ravel())]
        order_true = [heads[i] for i in np.argsort(-np.abs(true).ravel())]
        # reference gap responses: the full model's and the Bayes-optimal filter's
        clean = kp.to_inputs(ev); corrupt = clean.clone(); corrupt[:, GAP[0]:GAP[1]] = 0
        with torch.no_grad():
            ref_model = (model(corrupt) - model(clean))[:, READ_T]
        evx = {k: v.clone() for k, v in ev.items()}
        evx["y"][:, GAP[0]:GAP[1]] = 0; evx["mask"][:, GAP[0]:GAP[1]] = 0
        ref_bayes = (kp.bank_predict(evx) - kp.bank_predict(ev))[:, READ_T] / kp.SCALE
        ref = {"model": ref_model, "bayes": ref_bayes}
        r = {"atp": atp.tolist(), "true_patching": true.tolist(),
             "spearman_abs": _spearman(np.abs(atp).ravel(), np.abs(true).ravel()),
             "top4_overlap": len(set(order_atp[:4]) & set(order_true[:4])) / 4,
             "all_heads": circuit_scores(model, ev, heads, bank_mse, ref),
             "circuits": {}}
        for k in ks:
            rand = [heads[i] for i in rng.choice(len(heads), k, replace=False)]
            r["circuits"][k] = {"atp": circuit_scores(model, ev, order_atp[:k], bank_mse, ref),
                                "true_patching": circuit_scores(model, ev, order_true[:k], bank_mse, ref),
                                "random": circuit_scores(model, ev, rand, bank_mse, ref)}
        out[nm] = r
        if verbose:
            line = " | ".join(
                f"k={k}: AtP {c['atp']['faithfulness_to_model']:.2f} / patch {c['true_patching']['faithfulness_to_model']:.2f}"
                f" / random {c['random']['faithfulness_to_model']:.2f}" for k, c in r["circuits"].items())
            print(f"{nm:<8} AtP vs patching: Spearman {r['spearman_abs']:.2f}, top-4 overlap {r['top4_overlap']:.2f}"
                  f" | gap-response faithfulness {line}", flush=True)
    return out
