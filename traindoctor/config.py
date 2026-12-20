"""All thresholds in one place so they are easy to tune and to document."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class DoctorConfig:
    # --- statistics -------------------------------------------------------
    window: int = 50                  # healthy steps kept as the "normal" baseline
    min_samples: int = 20             # no statistical checks before this many healthy steps

    # --- detectors --------------------------------------------------------
    loss_spike_z: float = 8.0         # robust z-score above the rolling median ...
    loss_spike_ratio: float = 8.0     # ... AND at least this multiple of the median
    grad_explosion_z: float = 8.0
    grad_explosion_ratio: float = 5.0
    param_blowup_z: float = 10.0
    param_blowup_ratio: float = 3.0
    vanish_abs: float = 1e-7          # gradient norm below this ...
    vanish_steps: int = 30            # ... for this many consecutive steps
    plateau_window: int = 100         # compare two consecutive windows of this length
    plateau_min_rel_improvement: float = 1e-3
    advisory_cooldown: int = 200      # don't repeat advisory alerts more often than this (steps)
    stall_z: float = 10.0
    stall_ratio: float = 4.0
    stall_min_seconds: float = 0.005  # ignore data waits shorter than this
    check_lr_drift: bool = True       # only flags learning-rate INCREASES (see README)
    lr_drift_factor: float = 2.0
    mem_every: int = 10               # sample process memory every N steps
    mem_window: int = 60              # number of memory samples compared
    mem_growth_ratio: float = 1.25
    mem_growth_min_mb: float = 100.0

    # --- recovery ---------------------------------------------------------
    auto_recover: bool = True         # False = observe-only (log findings, never intervene)
    checkpoint_every: int = 50
    keep_checkpoints: int = 3
    quiet_steps_before_checkpoint: int = 5   # only checkpoint after a calm stretch
    rollback_after: int = 3           # this many flagged iterations in a row -> roll back
    lr_backoff: float = 0.5           # multiply LR by this after every rollback
    min_lr_fraction: float = 0.01     # never go below this fraction of the initial LR
    stall_mitigation_wait: float = 0.002   # max seconds to wait for a batch while a stall is active
    stall_hold_steps: int = 25        # keep mitigation on this long, then probe again
    ckpt_dir: Optional[str] = None    # also write checkpoints to disk when set
