"""kalmanterp: a Kalman-filter ground-truth benchmark for interpretability tools."""
from .pipeline import (
    generate, to_inputs, Tracker, run_with_head_cache, run_with_head_patch,
    gap_to_kf, next_obs_loss, SCALE, P0_DIAG,
)

__version__ = "0.1.0"
