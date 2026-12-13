"""Run every scored tool on the zoo and save one JSON file per tool. This produces the
numbers in the README's results section.

    python scripts/run_tools.py --out tool_results
    python scripts/run_tools.py --skip sae das_k       # leave some tools out
"""
import argparse, json, os, time
import torch
import kalmanterp as kt
from kalmanterp.sae import run_sae
from kalmanterp.steering import run_steering
from kalmanterp.circuits import run_circuits
from kalmanterp.das import run_das

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="tool_results")
ap.add_argument("--zoo", default="ahow2004/kalmanterp-zoo")
ap.add_argument("--skip", nargs="*", default=[], help="any of: probes sae steering circuits das das_k das_coast")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
zoo = kt.load_zoo(a.zoo)
print(zoo, "device", zoo.device, flush=True)


def save(name, obj):
    with open(os.path.join(a.out, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=1, default=str)


def step(name, fn):
    if name in a.skip:
        return
    t0 = time.time()
    print(f"=== {name}", flush=True)
    save(name, fn())
    print(f"=== {name} done in {time.time() - t0:.0f}s", flush=True)


step("probes", lambda: {"linear": kt.evaluate(kt.LinearProbe(), zoo), "mlp": kt.evaluate(kt.MLPProbe(), zoo)})
step("steering", lambda: run_steering(zoo))
step("circuits", lambda: run_circuits(zoo))
step("sae", lambda: {"topk": run_sae(zoo, layers=(1, 3), arch="topk"),
                     "standard": run_sae(zoo, models=["nope_s0", "rope_s0"], layers=(3,), arch="standard")})
step("das", lambda: run_das(zoo))
step("das_k", lambda: run_das(zoo, models=["nope_s0", "rope_s0"], layers=(1, 3), ks=(1, 2, 4, 8, 16),
                              include_untrained=False))
step("das_coast", lambda: run_das(zoo, layers=(0, 1, 2, 3), ks=(1, 2, 4, 8), coast=True, windows=(1, 4, 8)))
print("ALL_TOOLS_DONE", flush=True)
