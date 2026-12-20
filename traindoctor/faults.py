"""Chaos engineering for training: inject realistic failures on purpose, then see
whether they are caught. Each fault fires once, the first time training reaches its step."""
import math

import torch
from dataclasses import dataclass
from typing import List, Optional

FAULT_KINDS = ("loss_spike", "grad_explode", "nan_grad", "data_stall", "lr_blowup", "weight_corrupt")

DEFAULT_MAGNITUDE = {
    "loss_spike": 1e3,     # inputs of one batch multiplied by this (corrupt data)
    "grad_explode": 1e4,   # gradients multiplied by this for one step
    "nan_grad": 0.0,       # unused
    "data_stall": 0.03,    # seconds each slow batch fetch takes
    "lr_blowup": 40.0,     # learning rate multiplied by this and left that way (scheduler bug)
    "weight_corrupt": 1e3, # one weight tensor silently multiplied by this (bad restore, bit flip)
}


@dataclass(frozen=True)
class Fault:
    kind: str
    step: int
    magnitude: Optional[float] = None
    duration: int = 1      # only used by data_stall: number of slow fetches

    def mag(self) -> float:
        return DEFAULT_MAGNITUDE[self.kind] if self.magnitude is None else self.magnitude


class FaultInjector:
    def __init__(self, faults: List[Fault]):
        for f in faults:
            if f.kind not in FAULT_KINDS:
                raise ValueError(f"unknown fault kind {f.kind!r}; choose from {FAULT_KINDS}")
        self.faults = list(faults)
        self._fired = set()
        self._stall_left = 0
        self._stall_s = 0.0
        self.log: List[dict] = []

    def _take(self, kind: str, step: int) -> Optional[Fault]:
        for i, f in enumerate(self.faults):
            if f.kind == kind and i not in self._fired and step >= f.step:
                self._fired.add(i)
                self.log.append({"kind": kind, "step": step})
                return f
        return None

    # hooks called by the training loop --------------------------------------------
    def corrupt_batch(self, x, step):
        f = self._take("loss_spike", step)
        return x * f.mag() if f else x

    def after_backward(self, model, step):
        f = self._take("grad_explode", step)
        if f:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(f.mag())
        if self._take("nan_grad", step):
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.fill_(math.nan)
                    break

    def before_update(self, optimizer, step):
        f = self._take("lr_blowup", step)
        if f:
            for g in optimizer.param_groups:
                g["lr"] *= f.mag()
        f = self._take("weight_corrupt", step)
        if f:
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].mul_(f.mag())

    def stall_seconds(self, step) -> float:
        if self._stall_left > 0:
            self._stall_left -= 1
            return self._stall_s
        f = self._take("data_stall", step)
        if f:
            self._stall_left, self._stall_s = f.duration - 1, f.mag()
            return self._stall_s
        return 0.0
