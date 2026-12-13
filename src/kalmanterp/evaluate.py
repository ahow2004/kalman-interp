"""Score interpretability methods against the Kalman answer key.

A method claims to read quantities out of a model. kalmanterp checks those readouts
against the exact values from the Kalman filter, on held-out episodes, and against the
same method run on an untrained model of the same architecture.

    import kalmanterp as kt

    class MyMethod(kt.Method):
        name = "my_method"
        def fit(self, model, data):            # optional: train on the fit episodes
            ...
        def readout(self, model, data):        # return {target: tensor (n, T, k)}
            ...

    report = kt.evaluate(MyMethod(), kt.load_zoo())
    print(report.summary())

Targets a method can report (any subset):
    state_xh       Kalman state estimate [px, py, vx, vy]          shape (n, T, 4)
    log_cov_diag   log of the covariance diagonal                  shape (n, T, 4)
    gain_K         Kalman gains [x-pos, y-pos, x-vel, y-vel]        shape (n, T, 4)

Command line:
    kalmanterp-eval --method linear_probe
    kalmanterp-eval --method my_file.py:MyMethod --models nope_s0 rope_s0 --out report.json
    kalmanterp-eval --analysis patching
    kalmanterp-eval --analysis das --models nope_s0 --das_k 2 4 8
    kalmanterp-eval --analysis sae | steering | circuits
"""
import argparse, importlib.util, json, sys
import numpy as np
import torch
from . import pipeline as kp
from .analysis import targets, ridge_r2, patching
from .zoo import load_zoo, DEFAULT_REPO

SKIP_T = 4   # first steps are dominated by the prior; excluded from scoring


class Method:
    """Base class for an interpretability method under test."""
    name = "method"

    def fit(self, model, data):
        pass

    def readout(self, model, data):
        raise NotImplementedError


class LinearProbe(Method):
    """Ridge probe on the residual stream at one layer (default: last)."""
    name = "linear_probe"

    def __init__(self, layer=-1, lam=1e-2):
        self.layer, self.lam = layer, lam

    def _feats(self, model, data):
        with torch.no_grad():
            _, resid = model(kp.to_inputs(data), return_resid=True)
        return resid[self.layer].float()

    def fit(self, model, data):
        h = self._feats(model, data)
        self.W, self.mu, self.sd = {}, h.reshape(-1, h.shape[-1]).mean(0), h.reshape(-1, h.shape[-1]).std(0) + 1e-6
        for name, (Y, valid) in targets(data).items():
            valid = valid.clone(); valid[:, :SKIP_T] = False
            X = (h[valid] - self.mu) / self.sd
            X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
            A = X.T @ X + self.lam * len(X) * torch.eye(X.shape[1], device=X.device)
            self.W[name] = torch.linalg.solve(A, X.T @ Y[valid].float())

    def readout(self, model, data):
        h = (self._feats(model, data) - self.mu) / self.sd
        h = torch.cat([h, torch.ones(*h.shape[:-1], 1, device=h.device)], -1)
        return {name: h @ W for name, W in self.W.items()}


class MLPProbe(LinearProbe):
    """Two-layer MLP probe on the residual stream at one layer (default: last). Tests whether
    information a linear probe misses is present in nonlinear form. Keeps the epoch with the
    lowest loss on a held-out fifth of the fit episodes."""
    name = "mlp_probe"

    def __init__(self, layer=-1, hidden=256, epochs=60, lr=3e-3, batch=4096, seed=0):
        self.layer, self.hidden, self.epochs, self.lr, self.batch, self.seed = layer, hidden, epochs, lr, batch, seed

    def fit(self, model, data):
        h = self._feats(model, data)
        flat = h.reshape(-1, h.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        self.nets, self.ystats = {}, {}
        g = torch.Generator().manual_seed(self.seed)
        for name, (Y, valid) in targets(data).items():
            valid = valid.clone(); valid[:, :SKIP_T] = False
            X = (h[valid] - self.mu) / self.sd
            y = Y[valid].float()
            ym, ys = y.mean(0), y.std(0) + 1e-6
            y = (y - ym) / ys
            torch.manual_seed(self.seed)
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.GELU(),
                                      torch.nn.Linear(self.hidden, self.hidden), torch.nn.GELU(),
                                      torch.nn.Linear(self.hidden, y.shape[1])).to(X.device)
            # early stopping on a held-out 20% of the fit episodes (split by episode)
            ep_id = torch.arange(valid.shape[0], device=valid.device)[:, None].expand_as(valid)[valid]
            is_val = (ep_id % 5 == 0)
            Xt, yt, Xv, yv = X[~is_val], y[~is_val], X[is_val], y[is_val]
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            best, best_state = float("inf"), None
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(len(Xt), generator=g).to(X.device)
                for i in range(0, len(Xt), self.batch):
                    j = perm[i:i + self.batch]
                    loss = ((net(Xt[j]) - yt[j]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
                with torch.no_grad():
                    v = float(((net(Xv) - yv) ** 2).mean())
                if v < best:
                    best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
            net.load_state_dict(best_state)
            self.nets[name], self.ystats[name] = net.eval(), (ym, ys)

    def readout(self, model, data):
        h = (self._feats(model, data) - self.mu) / self.sd
        out = {}
        with torch.no_grad():
            for name, net in self.nets.items():
                ym, ys = self.ystats[name]
                out[name] = net(h) * ys + ym
        return out


BUILTIN = {"linear_probe": LinearProbe, "mlp_probe": MLPProbe}


def _subset(data, idx):
    return {k: v[idx] for k, v in data.items()}


def _score(preds, data):
    out = {}
    for name, (Y, valid) in targets(data).items():
        if name not in preds:
            continue
        valid = valid.clone(); valid[:, :SKIP_T] = False
        p, y = preds[name][valid].float(), Y[valid].float()
        r2 = 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        out[name] = float(r2.mean())
    return out


class Report(dict):
    def summary(self):
        from .cli import bar, bold, dim, accent
        lines = [bold(f"{self['method']}") + dim(f"  ·  {len(self['models'])} model(s)  ·  "
                                                 f"{self['n_test']} held-out episodes"), "",
                 bold(f"{'model':<10}{'target':<14}{'R²':>7}  {'':<20}{'untrained':>10}{'lift':>8}")]
        for nm, r in self["models"].items():
            for i, (t, v) in enumerate(r["trained"].items()):
                u = r["untrained"].get(t, float("nan"))
                lines.append(f"{nm if i == 0 else '':<10}{t:<14}{v:7.3f}  {accent(bar(v))}"
                             f"{u:10.3f}{v - u:+8.3f}")
        lines += ["", dim("R² against the exact Kalman filter; untrained = same probe on a random-init model")]
        return "\n".join(lines)


def evaluate(method, zoo, models=None, seed=0):
    """Fit the method on half of the shared eval episodes, score its readouts on the other
    half, for each trained model and for an untrained copy of the same architecture."""
    data = zoo.eval_set
    n = data["y"].shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(data["y"].device)
    fit_d, test_d = _subset(data, perm[: n // 2]), _subset(data, perm[n // 2:])
    rep = Report(method=getattr(method, "name", type(method).__name__), n_test=n - n // 2, models={})
    for nm in models or zoo.names:
        res = {}
        for tag, untrained in [("trained", False), ("untrained", True)]:
            model = zoo.load(nm, untrained=untrained)
            method.fit(model, fit_d)
            res[tag] = _score(method.readout(model, test_d), test_d)
        rep["models"][nm] = res
    return rep


def _load_method(spec, layer):
    if spec in BUILTIN:
        return BUILTIN[spec](layer=layer)
    path, _, cls = spec.partition(":")
    s = importlib.util.spec_from_file_location("user_method", path)
    mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
    return getattr(mod, cls)()


def main():
    ap = argparse.ArgumentParser(description="Score an interpretability method against the Kalman answer key")
    ap.add_argument("--zoo", default=DEFAULT_REPO, help="Hugging Face repo id or local zoo folder")
    ap.add_argument("--method", default="linear_probe", help="built-in name or path/to/file.py:ClassName")
    ap.add_argument("--analysis", choices=["patching", "das", "sae", "steering", "circuits"],
                    help="run a built-in analysis instead of a readout method")
    ap.add_argument("--sae_arch", choices=["topk", "standard"], default="topk")
    ap.add_argument("--sae_layers", type=int, nargs="*", default=[3])
    ap.add_argument("--das_k", type=int, nargs="*", default=[4], help="DAS subspace sizes (default: 4)")
    ap.add_argument("--das_layers", type=int, nargs="*", default=[0, 1, 2, 3], help="DAS layers")
    ap.add_argument("--das_epochs", type=int, default=4)
    ap.add_argument("--das_window", type=int, nargs="*", default=[1], help="DAS: number of positions swapped, ending at the swap step")
    ap.add_argument("--das_coast", action="store_true",
                    help="DAS: drop measurements after the swap and score multi-step extrapolation")
    ap.add_argument("--models", nargs="*", help="subset of zoo model names (default: all)")
    ap.add_argument("--layer", type=int, default=-1, help="layer for linear_probe / mlp_probe (default: last)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="write the full report as JSON")
    a = ap.parse_args()

    zoo = load_zoo(a.zoo, device=a.device)
    if a.analysis == "sae":
        from .sae import run_sae
        rep = run_sae(zoo, models=a.models, layers=tuple(a.sae_layers), arch=a.sae_arch)
    elif a.analysis == "steering":
        from .steering import run_steering
        rep = run_steering(zoo, models=a.models)
    elif a.analysis == "circuits":
        from .circuits import run_circuits
        rep = run_circuits(zoo, models=a.models)
    elif a.analysis == "das":
        from .das import run_das
        rep = run_das(zoo, models=a.models, layers=tuple(a.das_layers), ks=tuple(a.das_k), epochs=a.das_epochs,
                      coast=a.das_coast, windows=tuple(a.das_window))
    elif a.analysis == "patching":
        rep = {}
        for nm in a.models or zoo.names:
            heat, gt = patching(zoo.load(nm), zoo.eval_set)
            rep[nm] = {"heat": heat, **gt}
            print(f"{nm:<10} shift vs Bayes-optimal: ratio {gt['shift_vs_bayes_ratio']:.3f}, "
                  f"cosine {gt['shift_vs_bayes_cosine']:.3f}; strongest head "
                  f"layer {int(np.unravel_index(np.abs(np.array(heat)).argmax(), np.array(heat).shape)[0])}, "
                  f"head {int(np.unravel_index(np.abs(np.array(heat)).argmax(), np.array(heat).shape)[1])}")
    else:
        rep = evaluate(_load_method(a.method, a.layer), zoo, a.models)
        print(rep.summary())
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1, default=str)


if __name__ == "__main__":
    main()
