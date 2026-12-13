"""Score sparse autoencoders (trained with SAELens) against the Kalman variables.

For each model and layer, train an SAE on the residual stream with SAELens's own trainer,
then ask whether its features line up with what the model is known to compute: the Kalman
state estimate (position, velocity), its uncertainty (log covariance diagonal) and the gains.

    kalmanterp-eval --analysis sae                     # every zoo model, last layer, TopK SAE
    kalmanterp-eval --analysis sae --models nope_s0 --sae_arch standard --sae_layers 1 3

Per Kalman variable, on the shared held-out set:
  best_feature_corr   largest |correlation| between that variable and any single SAE feature
  top8_features_r2    held-out R^2 of a linear readout from the 8 features most correlated
                      with it (chosen on the fit half)
Plus SAE health: reconstruction R^2 (variance explained), mean active features (L0) and
the fraction of dead features. Activations are normalized to a fixed average norm during
training (Anthropic's April 2024 recipe, via SAELens), folded back into the weights after. Every number is repeated for an SAE trained the same way
on an untrained model of the same architecture.
"""
import numpy as np
import torch
from . import pipeline as kp
from .analysis import targets

VAR_NAMES = {
    "state_xh": ["pos_x", "pos_y", "vel_x", "vel_y"],
    "log_cov_diag": ["logvar_pos_x", "logvar_pos_y", "logvar_vel_x", "logvar_vel_y"],
    "gain_K": ["gain_pos_x", "gain_pos_y", "gain_vel_x", "gain_vel_y"],
}
SKIP_T = 4


def _saelens():
    try:
        import sae_lens as sl
    except ImportError as e:
        raise ImportError("SAE scoring needs SAELens: pip install \"kalmanterp[sae]\"") from e
    return sl


@torch.no_grad()
def collect(model, layer, n_episodes, seed, device, batch=2048):
    """Residual-stream activations (after block `layer`) on fresh episodes, all timesteps."""
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, n_episodes, batch):
        d = kp.generate(min(batch, n_episodes - i), 64, g, device)
        _, resid = model(kp.to_inputs(d), return_resid=True)
        out.append(resid[layer + 1][:, SKIP_T:].reshape(-1, resid[0].shape[-1]))
    return torch.cat(out)


def _provider(acts, batch, seed):
    g = torch.Generator(device=acts.device).manual_seed(seed)
    while True:
        idx = torch.randint(0, len(acts), (batch,), generator=g, device=acts.device)
        yield acts[idx]


def train_sae(acts, arch="topk", expansion=4, k=32, l1=5.0, samples=16_000_000, batch=4096, seed=0):
    sl = _saelens()
    d_in = acts.shape[1]
    dev = str(acts.device)
    torch.manual_seed(seed)
    if arch == "topk":
        cfg = sl.TopKTrainingSAEConfig(d_in=d_in, d_sae=d_in * expansion, k=k, device=dev,
                                       normalize_activations="expected_average_only_in")
        sae = sl.TopKTrainingSAE(cfg)
    else:
        cfg = sl.StandardTrainingSAEConfig(d_in=d_in, d_sae=d_in * expansion, l1_coefficient=l1, device=dev,
                                           normalize_activations="expected_average_only_in")
        sae = sl.StandardTrainingSAE(cfg)
    from sae_lens.config import SAETrainerConfig
    tcfg = SAETrainerConfig(total_training_samples=samples, train_batch_size_samples=batch,
                               lr=3e-4, lr_end=3e-5, lr_scheduler_name="cosineannealing",
                               lr_decay_steps=max(1, samples // batch - 100), device=dev, lr_warm_up_steps=100)
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):        # silence the progress bar
        sl.SAETrainer(tcfg, sae, _provider(acts, batch, seed)).fit()
    return sae.eval()


@torch.no_grad()
def score_sae(sae, model, layer, ev):
    """Feature/variable alignment on the shared eval set (fit half chooses, test half scores)."""
    _, resid = model(kp.to_inputs(ev), return_resid=True)
    h = resid[layer + 1]
    f = sae.encode(h.reshape(-1, h.shape[-1])).reshape(*h.shape[:2], -1)
    recon = sae.decode(f.reshape(-1, f.shape[-1])).reshape(h.shape)
    valid_all = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
    valid_all[:, :SKIP_T] = False
    hv, rv = h[valid_all], recon[valid_all]
    fv = f[valid_all]
    health = {"recon_r2": float(1 - ((hv - rv) ** 2).sum() / ((hv - hv.mean(0)) ** 2).sum()),
              "l0": float((fv > 0).float().sum(1).mean()),
              "dead_frac": float(((fv > 0).sum(0) == 0).float().mean())}
    n = h.shape[0]
    half = n // 2
    out = {}
    for tname, (Y, valid) in targets(ev).items():
        valid = valid.clone(); valid[:, :SKIP_T] = False
        tr, te = valid.clone(), valid.clone(); tr[half:] = False; te[:half] = False
        Ftr, Fte = f[tr].float(), f[te].float()
        for j, vname in enumerate(VAR_NAMES[tname]):
            ytr, yte = Y[tr][:, j].float(), Y[te][:, j].float()
            # correlation of each feature with the variable (fit half), dead features excluded
            Fc = Ftr - Ftr.mean(0); yc = ytr - ytr.mean()
            corr = (Fc * yc[:, None]).sum(0) / (Fc.norm(dim=0) * yc.norm() + 1e-9)
            top = corr.abs().argsort(descending=True)[:8]
            # held-out single-feature correlation of the best feature
            b = top[0]
            fb, yb = Fte[:, b] - Fte[:, b].mean(), yte - yte.mean()
            best = float((fb * yb).sum() / (fb.norm() * yb.norm() + 1e-9))
            # held-out R^2 from the top-8 features (least squares on the fit half)
            Xtr = torch.cat([Ftr[:, top], torch.ones(len(Ftr), 1, device=f.device)], 1)
            Xte = torch.cat([Fte[:, top], torch.ones(len(Fte), 1, device=f.device)], 1)
            w = torch.linalg.lstsq(Xtr, ytr[:, None]).solution
            r2 = float(1 - ((Xte @ w)[:, 0] - yte).pow(2).sum() / (yte - yte.mean()).pow(2).sum())
            out[vname] = {"best_feature_corr": abs(best), "top8_features_r2": r2}
    return {"health": health, "variables": out}


def run_sae(zoo, models=None, layers=(3,), arch="topk", n_episodes=16384, samples=16_000_000,
            include_untrained=True, verbose=True):
    res = {}
    ev = zoo.eval_set
    for nm in models or zoo.names:
        res[nm] = {}
        for tag, untrained in [("trained", False)] + ([("untrained", True)] if include_untrained else []):
            model = zoo.load(nm, untrained=untrained)
            for layer in layers:
                acts = collect(model, layer, n_episodes, 3003, zoo.device)
                sae = train_sae(acts, arch=arch, samples=samples)
                r = score_sae(sae, model, layer, ev)
                res[nm][f"{tag}_L{layer}"] = r
                if verbose:
                    v = r["variables"]
                    grp = lambda keys: np.mean([v[k]["top8_features_r2"] for k in keys])
                    print(f"{nm:<8} {tag:<9} L{layer} {arch}: recon {r['health']['recon_r2']:.3f} "
                          f"L0 {r['health']['l0']:.1f} dead {r['health']['dead_frac']:.2f} | top-8 R2: "
                          f"pos {grp(['pos_x','pos_y']):.3f} vel {grp(['vel_x','vel_y']):.3f} "
                          f"logvar {grp(VAR_NAMES['log_cov_diag']):.3f} gain {grp(VAR_NAMES['gain_K']):.3f} | "
                          f"best single feature |r|: vel {np.mean([v[k]['best_feature_corr'] for k in ['vel_x','vel_y']]):.3f} "
                          f"logvar {np.mean([v[k]['best_feature_corr'] for k in VAR_NAMES['log_cov_diag']]):.3f}",
                          flush=True)
    return res
