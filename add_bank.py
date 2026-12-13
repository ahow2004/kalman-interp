"""Score finished runs against the Bayes-optimal filter bank (unknown q, r).
Rebuilds each run's eval and OOD sets from the same seeds the run used.
Usage: python add_bank.py runs/*"""
import json, sys, torch
import kalman_pipeline as kp

dev = "cuda" if torch.cuda.is_available() else "cpu"
for run in sys.argv[1:]:
    ck = torch.load(f"{run}/model.pt", map_location=dev)
    c = ck["config"]
    model = kp.Tracker(d=c["d"], layers=c["layers"], heads=c["heads"], pos=c["pos"]).to(dev)
    model.load_state_dict(ck["state_dict"]); model.eval()
    egen = torch.Generator(device=dev).manual_seed(10_000 + c["seed"])
    G = lambda n, T, **kw: kp.generate(n, T, egen, dev, **kw)
    ev = G(c["n_eval"], c["T"], p_drop=c["p_drop"])
    lim = (ev["y"].abs() / kp.SCALE).amax(dim=(0, 1, 2)).item()
    long = G(4 * c["n_eval"], 2 * c["T"], p_drop=c["p_drop"])
    inr = (long["y"].abs() / kp.SCALE).amax(dim=(1, 2)) <= lim
    drop = G(c["n_eval"], c["T"], p_drop=0.5)
    bl = kp.bank_predict(long)
    res = {
        "in_dist": kp.gap_to_kf(model, ev, per_t=True, bank=kp.bank_predict(ev)),
        "long_T2x": kp.gap_to_kf(model, long, per_t=True, bank=bl),
        "long_T2x_inrange": kp.gap_to_kf(model, long, per_t=True, keep=inr, bank=bl),
        "drop_0.5": kp.gap_to_kf(model, drop, per_t=True, bank=kp.bank_predict(drop)),
    }
    with open(f"{run}/bank_metrics.json", "w") as f:
        json.dump(res, f, indent=1)
    print(run, json.dumps({k: {kk: round(vv, 2) for kk, vv in v.items() if not kk.endswith("_by_t")} for k, v in res.items()}), flush=True)
