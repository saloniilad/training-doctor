"""Detectors: turn raw per-step signals into named findings (pure Python, no torch)."""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict, List

from .config import DoctorConfig
from .signals import StepSignals
from .stats import RobustWindow, finite


class Kind(str, Enum):
    NAN_LOSS = "nan_loss"
    NAN_GRAD = "nan_grad"
    PARAM_NONFINITE = "param_nonfinite"
    PARAM_BLOWUP = "param_blowup"
    LOSS_SPIKE = "loss_spike"
    GRAD_EXPLOSION = "grad_explosion"
    GRAD_VANISHING = "grad_vanishing"
    LOSS_PLATEAU = "loss_plateau"
    DATA_STALL = "data_stall"
    LR_DRIFT = "lr_drift"
    MEMORY_GROWTH = "memory_growth"


class Severity(IntEnum):
    INFO = 0
    WARNING = 1
    CRITICAL = 2


# Kinds the doctor only reports (it never changes the run because of them).
ADVISORY = {Kind.GRAD_VANISHING, Kind.LOSS_PLATEAU, Kind.MEMORY_GROWTH}


@dataclass
class Finding:
    kind: Kind
    severity: Severity
    step: int
    message: str
    evidence: Dict[str, float] = field(default_factory=dict)


class Detectors:
    def __init__(self, cfg: DoctorConfig):
        self.cfg = cfg
        self.loss = RobustWindow(cfg.window, cfg.min_samples)
        self.grad = RobustWindow(cfg.window, cfg.min_samples)
        self.param = RobustWindow(cfg.window, cfg.min_samples)
        self.wait = RobustWindow(cfg.window, cfg.min_samples, rel_floor=0.5, abs_floor=1e-4)
        self.loss_hist = deque(maxlen=2 * cfg.plateau_window)
        self.grad_tail = deque(maxlen=cfg.vanish_steps)
        self.mem_hist = deque(maxlen=cfg.mem_window)
        self._last_advisory: Dict[Kind, int] = {}

    # ------------------------------------------------------------------ check
    def check(self, s: StepSignals, expected_lr: float) -> List[Finding]:
        c, out = self.cfg, []

        def add(kind, sev, msg, **ev):
            out.append(Finding(kind, sev, s.step, msg, ev))

        # 1. hard numerical failures -------------------------------------------------
        if not finite(s.loss):
            add(Kind.NAN_LOSS, Severity.CRITICAL, "loss is NaN/Inf", loss=s.loss)
        if not finite(s.grad_norm):
            add(Kind.NAN_GRAD, Severity.CRITICAL, "gradient norm is NaN/Inf", grad_norm=s.grad_norm)
        if not finite(s.param_norm):
            add(Kind.PARAM_NONFINITE, Severity.CRITICAL, "weights contain NaN/Inf",
                param_norm=s.param_norm)

        # 2. statistical anomalies vs. the recent healthy baseline --------------------
        if finite(s.loss) and self.loss.ready():
            med, z = self.loss.median(), self.loss.zscore(s.loss)
            if z > c.loss_spike_z and s.loss > c.loss_spike_ratio * med:
                add(Kind.LOSS_SPIKE, Severity.WARNING,
                    f"loss {s.loss:.4g} is {s.loss / max(med, 1e-12):.1f}x the recent median",
                    loss=s.loss, median=med, z=z)
        if finite(s.grad_norm) and self.grad.ready():
            med, z = self.grad.median(), self.grad.zscore(s.grad_norm)
            if z > c.grad_explosion_z and s.grad_norm > c.grad_explosion_ratio * med:
                add(Kind.GRAD_EXPLOSION, Severity.WARNING,
                    f"gradient norm {s.grad_norm:.4g} is {s.grad_norm / max(med, 1e-12):.1f}x the recent median",
                    grad_norm=s.grad_norm, median=med, z=z)
        if finite(s.param_norm) and self.param.ready():
            med, z = self.param.median(), self.param.zscore(s.param_norm)
            if z > c.param_blowup_z and s.param_norm > c.param_blowup_ratio * med:
                add(Kind.PARAM_BLOWUP, Severity.CRITICAL,
                    f"weight norm {s.param_norm:.4g} is {s.param_norm / max(med, 1e-12):.1f}x the recent median",
                    param_norm=s.param_norm, median=med, z=z)

        # 3. input pipeline ---------------------------------------------------------
        if s.data_wait > c.stall_min_seconds and self.wait.ready():
            med, z = self.wait.median(), self.wait.zscore(s.data_wait)
            if z > c.stall_z and s.data_wait > c.stall_ratio * max(med, 1e-6):
                add(Kind.DATA_STALL, Severity.WARNING,
                    f"waited {s.data_wait * 1000:.0f} ms for a batch (normally {med * 1000:.2f} ms)",
                    data_wait=s.data_wait, median=med)

        # 4. learning-rate drift ------------------------------------------------------
        if c.check_lr_drift and s.lr > expected_lr * c.lr_drift_factor:
            add(Kind.LR_DRIFT, Severity.CRITICAL,
                f"learning rate is {s.lr:.4g} but {expected_lr:.4g} was expected",
                lr=s.lr, expected=expected_lr)

        # 5. slow-burn advisories (reported, never acted on) ----------------------------
        if len(self.grad_tail) == c.vanish_steps and max(self.grad_tail) < c.vanish_abs:
            self._advise(out, s, Kind.GRAD_VANISHING,
                         f"gradient norm below {c.vanish_abs:g} for {c.vanish_steps} steps")
        if len(self.loss_hist) == 2 * c.plateau_window:
            h = list(self.loss_hist)
            old = sum(h[:c.plateau_window]) / c.plateau_window
            new = sum(h[c.plateau_window:]) / c.plateau_window
            rel = (old - new) / max(abs(old), 1e-12)
            if rel < c.plateau_min_rel_improvement:
                self._advise(out, s, Kind.LOSS_PLATEAU,
                             f"loss improved only {rel * 100:.3f}% over the last {c.plateau_window} steps")
        if len(self.mem_hist) == c.mem_window:
            q = c.mem_window // 4
            h = list(self.mem_hist)
            first, last = sum(h[:q]) / q, sum(h[-q:]) / q
            if last > c.mem_growth_ratio * first and last - first > c.mem_growth_min_mb:
                self._advise(out, s, Kind.MEMORY_GROWTH,
                             f"process memory grew from {first:.0f} MB to {last:.0f} MB (possible leak)")
        return out

    def _advise(self, out, s, kind, msg):
        last = self._last_advisory.get(kind, -10 ** 9)
        if s.step - last >= self.cfg.advisory_cooldown:
            self._last_advisory[kind] = s.step
            out.append(Finding(kind, Severity.INFO, s.step, msg))

    def reset_baselines(self) -> None:
        """Forget what 'normal' looked like. Called after a rollback: the restored model is
        at an earlier point of training, so its loss/gradients legitimately differ from the
        recent past, and judging it against the old baseline would cause a rollback storm."""
        self.loss.values.clear(); self.loss._cache = None
        self.grad.values.clear(); self.grad._cache = None
        self.param.values.clear(); self.param._cache = None
        self.loss_hist.clear()
        self.grad_tail.clear()

    # ---------------------------------------------------------------- observe
    def observe(self, s: StepSignals) -> None:
        """Add a HEALTHY step to the baselines. Anomalous steps are never added,
        so a failure can't redefine what 'normal' looks like."""
        self.loss.add(s.loss)
        self.grad.add(s.grad_norm)
        self.param.add(s.param_norm)
        self.wait.add(s.data_wait)
        if finite(s.loss):
            self.loss_hist.append(s.loss)
        if finite(s.grad_norm):
            self.grad_tail.append(s.grad_norm)
        if s.memory_mb is not None:
            self.mem_hist.append(s.memory_mb)
