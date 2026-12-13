"""Fast CPU checks of the ground truth and the package entry points."""
import torch
import kalmanterp as kt
from kalmanterp import pipeline as kp
from kalmanterp.cli import main as cli_main, bar


def _data(n=32, T=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return kp.generate(n, T, g, "cpu")


def test_kf_predict_matches_generator():
    d = _data()
    pred = kp.kf_predict(d["y"], d["mask"], d["q"], d["r"])
    assert torch.allclose(pred.float(), d["pred_next"].float(), atol=1e-3)


def test_fixed_noise_and_mask_are_respected():
    d = _data()
    g = torch.Generator().manual_seed(1)
    e = kp.generate(32, 24, g, "cpu", q=d["q"], r=d["r"], mask=d["mask"])
    assert torch.equal(e["q"], d["q"]) and torch.equal(e["r"], d["r"])
    assert torch.equal(e["mask"].bool(), d["mask"].bool())
    assert torch.allclose(e["P"], d["P"], atol=1e-5)      # same q, r, mask: same covariance


def test_bank_is_close_to_oracle():
    d = _data(n=64, T=48)
    bank = kp.bank_predict(d)
    y1, m = d["y"][:, 1:], d["mask"][:, 1:].bool()
    kf = ((d["pred_next"][:, :-1] - y1) ** 2).sum(-1)[m].mean()
    bk = ((bank[:, :-1] - y1) ** 2).sum(-1)[m].mean()
    assert bk >= kf * 0.99 and bk < kf * 1.15


def test_tracker_forward_shapes():
    for pos in ("none", "rope"):
        model = kp.Tracker(d=32, layers=2, heads=2, pos=pos)
        x = kp.to_inputs(_data(n=4, T=16))
        out, resid = model(x, return_resid=True)
        assert out.shape == (4, 16, 2) and len(resid) == 3


def test_cli_banner_and_version(capsys):
    cli_main([])
    cli_main(["version"])
    out = capsys.readouterr().out
    assert "kalmanterp" in out and kt.__version__ in out


def test_bar_bounds():
    assert bar(-1).strip() == "" and len(bar(2)) == 20
