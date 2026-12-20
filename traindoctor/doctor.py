"""The Doctor: watch -> detect -> diagnose -> act.

Usage in any PyTorch loop:

    doctor = Doctor(); doctor.start(model, optimizer)
    ...
    loss.backward()
    d = doctor.inspect(model, optimizer, loss, step, data_wait=wait)
    if d.action is Action.PROCEED:
        optimizer.step(); step += 1
        doctor.commit(model, optimizer, step, applied=True)
    elif d.action is Action.ROLLBACK:
        step = d.restored_step          # weights + optimizer already restored
    # Action.SKIP_UPDATE: just don't call optimizer.step()
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional

import torch

from .checkpoint import CheckpointManager
from .config import DoctorConfig
from .detectors import ADVISORY, Detectors, Finding, Kind, Severity
from .diagnosis import Diagnosis, diagnose
from .signals import StepSignals

try:                                    # optional: memory-leak advisory
    import psutil
    _PROC = psutil.Process()
except Exception:                       # pragma: no cover
    _PROC = None


class Action(str, Enum):
    PROCEED = "proceed"
    SKIP_UPDATE = "skip_update"
    ROLLBACK = "rollback"


@dataclass
class Decision:
    action: Action = Action.PROCEED
    findings: List[Finding] = field(default_factory=list)
    diagnosis: Optional[Diagnosis] = None
    restored_step: Optional[int] = None
    note: str = ""


_SKIP_KINDS = {Kind.NAN_LOSS, Kind.NAN_GRAD, Kind.LOSS_SPIKE, Kind.GRAD_EXPLOSION}
_ROLLBACK_KINDS = {Kind.PARAM_NONFINITE, Kind.PARAM_BLOWUP}


def _norm_t(tensors) -> torch.Tensor:
    """Global L2 norm of a list of tensors, as a 0-d tensor."""
    if not tensors:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(tensors)))


class Doctor:
    def __init__(self, config: Optional[DoctorConfig] = None,
                 lr_fn: Optional[Callable[[int], float]] = None):
        self.cfg = config or DoctorConfig()
        self.lr_fn = lr_fn
        self.detectors = Detectors(self.cfg)
        self.ckpt = CheckpointManager(self.cfg.keep_checkpoints, self.cfg.ckpt_dir)
        self.events: List[Dict] = []
        self.lr_scale = 1.0
        self.base_lr = None
        self.consec = 0
        self.quiet = 0
        self.last_restore_seconds = 0.0
        self.counts = {"skipped_updates": 0, "rollbacks": 0, "lr_fixes": 0,
                       "stall_mitigations": 0, "checkpoints": 0}
        self._stall_until = -1
        self._last_sig: Optional[StepSignals] = None
        self._last_findings: List[Finding] = []
        self._rb_target, self._rb_repeats = None, 0

    # ----------------------------------------------------------------- setup
    def start(self, model, optimizer) -> None:
        self.base_lr = optimizer.param_groups[0]["lr"]
        if self.ckpt.save(0, model, optimizer):
            self.counts["checkpoints"] += 1

    def expected_lr(self, step: int) -> float:
        base = self.lr_fn(step) if self.lr_fn else self.base_lr
        return max(base * self.lr_scale, self.base_lr * self.cfg.min_lr_fraction)

    @property
    def data_max_wait(self) -> Optional[float]:
        """Seconds the loader may wait for a batch (None = wait as long as it takes)."""
        return self.cfg.stall_mitigation_wait if self._stall_active else None

    @property
    def _stall_active(self) -> bool:
        return self._last_sig is not None and self._last_sig.step < self._stall_until

    # --------------------------------------------------------------- inspect
    def inspect(self, model, optimizer, loss, step: int, data_wait: float = 0.0) -> Decision:
        sig = self._collect(model, optimizer, loss, step, data_wait)
        self._last_sig = sig
        findings = self.detectors.check(sig, self.expected_lr(step))
        self._last_findings = findings
        kinds = {f.kind for f in findings}
        diag = diagnose(findings)
        decision = Decision(findings=findings, diagnosis=diag)

        for f in findings:
            if f.kind in ADVISORY:
                self._log(step, [f.kind.value], "advisory", str(diag) if diag else f.message)

        if not self.cfg.auto_recover:
            if findings:
                self._log(step, [k.value for k in kinds], "observe_only", str(diag) if diag else "")
            return decision

        actionable = kinds - ADVISORY

        # data stalls: stop waiting on the slow source for a while
        if Kind.DATA_STALL in kinds:
            if step >= self._stall_until:
                self.counts["stall_mitigations"] += 1
            self._stall_until = step + self.cfg.stall_hold_steps
            self._log(step, ["data_stall"], "reuse_last_batch", str(diag))

        # learning-rate drift: fix it *before* the update is applied
        if Kind.LR_DRIFT in kinds:
            lr = self.expected_lr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr
            self.counts["lr_fixes"] += 1
            self._log(step, ["lr_drift"], "restore_lr", str(diag))

        harmful = actionable & (_SKIP_KINDS | _ROLLBACK_KINDS)
        if not harmful:
            self.consec = 0
            self.quiet = self.quiet + 1 if not actionable - {Kind.DATA_STALL} else 0
            return decision

        self.quiet = 0
        self.consec += 1
        if (kinds & _ROLLBACK_KINDS) or self.consec >= self.cfg.rollback_after:
            decision.action = Action.ROLLBACK
            decision.restored_step = self._rollback(model, optimizer)
            decision.note = f"restored step {decision.restored_step}, lr scale now {self.lr_scale:.3g}"
            self.consec = 0
            self.counts["rollbacks"] += 1
            self._log(step, [k.value for k in harmful], "rollback", f"{diag} [{decision.note}]")
        else:
            decision.action = Action.SKIP_UPDATE
            self.counts["skipped_updates"] += 1
            self._log(step, [k.value for k in harmful], "skip_update", str(diag))
        return decision

    # ---------------------------------------------------------------- commit
    def commit(self, model, optimizer, step: int, applied: bool) -> float:
        """Call after an update was applied. Returns seconds spent checkpointing."""
        sig, findings = self._last_sig, self._last_findings
        if sig is None or not applied:
            return 0.0
        # Don't learn "normal" from harmful steps, or from steps trained on a repeated
        # (cached) batch while a data stall is being worked around.
        if not self._stall_active and not any(f.kind in (_SKIP_KINDS | _ROLLBACK_KINDS) for f in findings):
            self.detectors.observe(sig)
        spent = 0.0
        if step % self.cfg.checkpoint_every == 0 and self.quiet >= self.cfg.quiet_steps_before_checkpoint:
            t0 = time.perf_counter()
            if self.ckpt.save(step, model, optimizer):
                self.counts["checkpoints"] += 1
            spent = time.perf_counter() - t0
        return spent

    # --------------------------------------------------------------- helpers
    def _rollback(self, model, optimizer) -> int:
        t0 = time.perf_counter()
        ck = self.ckpt.latest()
        # if rolling back to the same checkpoint keeps failing, that checkpoint may be poisoned
        self._rb_repeats = self._rb_repeats + 1 if ck.step == self._rb_target else 1
        self._rb_target = ck.step
        if self._rb_repeats >= 2 and len(self.ckpt) > 1:
            self.ckpt.drop_latest()
            ck = self.ckpt.latest()
            self._rb_target, self._rb_repeats = ck.step, 1
        self.ckpt.restore(ck, model, optimizer)
        self.lr_scale = max(self.lr_scale * self.cfg.lr_backoff, self.cfg.min_lr_fraction)
        lr = self.expected_lr(ck.step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        self.detectors.reset_baselines()
        self.last_restore_seconds = time.perf_counter() - t0
        return ck.step

    def _collect(self, model, optimizer, loss, step, data_wait) -> StepSignals:
        params = list(model.parameters())
        mem = None
        if _PROC is not None and step % self.cfg.mem_every == 0:
            mem = _PROC.memory_info().rss / 2 ** 20
        grads = [p.grad.detach() for p in params if p.grad is not None]
        norms = [_norm_t(grads), _norm_t([p.detach() for p in params])]
        loss_v, grad_norm, param_norm = torch.stack([loss.detach().float()] + norms).tolist()  # one sync
        return StepSignals(
            step=step,
            loss=loss_v,
            grad_norm=grad_norm,
            param_norm=param_norm,
            lr=optimizer.param_groups[0]["lr"],
            data_wait=data_wait,
            memory_mb=mem,
        )

    def _log(self, step, kinds, action, detail):
        self.events.append({"step": step, "kinds": kinds, "action": action, "detail": detail})

    def summary(self) -> Dict:
        return {"counts": dict(self.counts), "events": list(self.events), "lr_scale": self.lr_scale}
