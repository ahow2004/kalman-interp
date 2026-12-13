"""The kalmanterp model zoo: trained trackers plus a shared held-out set with full ground truth.

    zoo = load_zoo()                       # downloads from the Hugging Face Hub
    zoo = load_zoo("path/to/zoo")          # or a local folder with the same layout
    model = zoo.load("nope_s0")
    data = zoo.eval_set                    # dict of tensors: y, mask, x, xh, P, K, K_full, ...

Layout of a zoo folder:
    zoo.json                    manifest: model names, configs, scores
    shared_eval.npz             shared held-out episodes with Kalman and filter-bank ground truth
                                (or shared_eval_part0.npz, part1, ... : the same set split by episode)
    models/<name>/model.pt      weights + training config
    models/<name>/metrics.json  training curve and out-of-distribution results
"""
import glob, json, os, shutil
import numpy as np
import torch
from . import pipeline as kp

DEFAULT_REPO = "ahow2004/kalmanterp-zoo"


class Zoo:
    def __init__(self, root, device=None):
        self.root = root
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with open(os.path.join(root, "zoo.json")) as f:
            self.manifest = json.load(f)
        self.names = [m["name"] for m in self.manifest["models"]]
        self._eval = None

    @property
    def eval_set(self):
        if self._eval is None:
            whole = os.path.join(self.root, "shared_eval.npz")
            parts = [whole] if os.path.exists(whole) else sorted(
                glob.glob(os.path.join(self.root, "shared_eval_part*.npz")),
                key=lambda p: int(p.rsplit("part", 1)[1].split(".")[0]))
            zs = [np.load(p) for p in parts]
            self._eval = {k: torch.from_numpy(np.concatenate([z[k] for z in zs])).to(self.device)
                          for k in zs[0].files}
        return self._eval

    def config(self, name):
        return next(m["config"] for m in self.manifest["models"] if m["name"] == name)

    def load(self, name, untrained=False, seed=123):
        """The trained model, or with untrained=True a freshly initialised one of the same
        architecture (a standard control)."""
        c = self.config(name)
        if untrained:
            torch.manual_seed(seed)
        m = kp.Tracker(d=c["d"], layers=c["layers"], heads=c["heads"], pos=c["pos"]).to(self.device)
        if not untrained:
            ck = torch.load(os.path.join(self.root, "models", name, "model.pt"), map_location=self.device)
            m.load_state_dict(ck["state_dict"])
        return m.eval()

    def __repr__(self):
        return f"Zoo({len(self.names)} models: {', '.join(self.names)})"


def load_zoo(source=DEFAULT_REPO, device=None, revision=None):
    """Load the zoo from a local folder, or download it from the Hugging Face Hub."""
    if os.path.isdir(source):
        return Zoo(source, device)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError("Downloading the zoo needs huggingface_hub: pip install 'kalmanterp[zoo]'") from e
    root = snapshot_download(repo_id=source, repo_type="model", revision=revision)
    return Zoo(root, device)


def build_zoo(runs, shared_eval, out, fir_json=None, shards=1):
    """Assemble a zoo folder from training run folders and a shared_eval.npz.
    shards > 1 splits the eval set by episode into smaller files (for upload size limits)."""
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    if shards == 1:
        shutil.copy(shared_eval, os.path.join(out, "shared_eval.npz"))
    else:
        z = np.load(shared_eval)
        for i, idx in enumerate(np.array_split(np.arange(len(z["q"])), shards)):
            np.savez_compressed(os.path.join(out, f"shared_eval_part{i}.npz"), **{k: z[k][idx] for k in z.files})
    entries = []
    fir = json.load(open(fir_json)) if fir_json else {}
    for run in runs:
        name = os.path.basename(run.rstrip("/"))
        dst = os.path.join(out, "models", name)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(os.path.join(run, "model.pt"), dst)
        shutil.copy(os.path.join(run, "metrics.json"), dst)
        cfg = torch.load(os.path.join(run, "model.pt"), map_location="cpu")["config"]
        entry = {"name": name, "config": {k: cfg[k] for k in
                 ["pos", "d", "layers", "heads", "T", "p_drop", "lr", "steps", "batch", "seed"]}}
        if name in fir.get("models", {}):
            entry["excess_over_bayes_pct"] = fir["models"][name]
        entries.append(entry)
    with open(os.path.join(out, "zoo.json"), "w") as f:
        json.dump({"version": 1, "task": "2D constant-velocity tracking, dropouts p=0.2, "
                   "per-episode noise; ground truth from exact Kalman filter and Bayes filter bank",
                   "models": entries}, f, indent=1)
    return out
