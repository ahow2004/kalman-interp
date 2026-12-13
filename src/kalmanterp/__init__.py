"""kalmanterp: a Kalman-filter ground-truth benchmark for interpretability tools."""
from .pipeline import (
    generate, bank_predict, kf_predict, to_inputs, Tracker, run_with_head_cache, run_with_head_patch,
    gap_to_kf, next_obs_loss, SCALE, P0_DIAG,
)
from .zoo import Zoo, load_zoo, build_zoo
from .evaluate import Method, LinearProbe, MLPProbe, evaluate, Report
from .analysis import targets

__version__ = "0.3.0"
