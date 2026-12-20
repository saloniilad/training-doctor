"""Turn a set of findings into a likely root cause and a suggested fix."""
from dataclasses import dataclass
from typing import List, Optional

from .detectors import ADVISORY, Finding, Kind


@dataclass
class Diagnosis:
    cause: str
    fix: str

    def __str__(self):
        return f"{self.cause} -> {self.fix}"


def diagnose(findings: List[Finding]) -> Optional[Diagnosis]:
    kinds = {f.kind for f in findings}
    if not kinds:
        return None

    if Kind.LR_DRIFT in kinds:
        return Diagnosis("learning rate changed unexpectedly (scheduler bug or a bad override)",
                         "restore the expected learning rate before the update is applied")
    if Kind.PARAM_NONFINITE in kinds:
        return Diagnosis("weights already contain NaN/Inf: a bad update got through earlier",
                         "roll back to the last good checkpoint and lower the learning rate")
    if Kind.PARAM_BLOWUP in kinds:
        return Diagnosis("weights are blowing up (training is diverging)",
                         "roll back to the last good checkpoint and lower the learning rate")
    if Kind.NAN_LOSS in kinds:
        return Diagnosis("non-finite loss: corrupt inputs or numerical overflow in the forward pass",
                         "skip this update; if it repeats, roll back and lower the learning rate")
    if Kind.NAN_GRAD in kinds:
        return Diagnosis("non-finite gradients from a finite loss: overflow/underflow in backward "
                         "(e.g. log(0), division by zero, fp16 overflow)",
                         "skip this update; consider gradient clipping or loss scaling")
    if Kind.LOSS_SPIKE in kinds and Kind.GRAD_EXPLOSION in kinds:
        return Diagnosis("outlier batch producing an exploding update (corrupt inputs or labels)",
                         "skip this update so the weights are never touched")
    if Kind.LOSS_SPIKE in kinds:
        return Diagnosis("outlier batch (loss far above its recent range)",
                         "skip this update; inspect the data if it recurs")
    if Kind.GRAD_EXPLOSION in kinds:
        return Diagnosis("gradient explosion (learning rate too high or an unstable layer)",
                         "skip this update; consider gradient clipping or a lower learning rate")
    if Kind.DATA_STALL in kinds:
        return Diagnosis("input pipeline stall: step time is dominated by waiting for data "
                         "(slow storage or a hung loader worker)",
                         "stop waiting on the slow source and reuse the last batch; probe again later")

    advisory = [f for f in findings if f.kind in ADVISORY]
    if advisory:
        f = advisory[0]
        fixes = {
            Kind.GRAD_VANISHING: ("vanishing gradients", "check activations, initialisation and learning rate"),
            Kind.LOSS_PLATEAU: ("learning has stalled or converged", "stop early, or try a learning-rate decay"),
            Kind.MEMORY_GROWTH: ("possible memory leak", "check for tensors kept alive across steps (e.g. storing loss without .item())"),
        }
        cause, fix = fixes[f.kind]
        return Diagnosis(cause, fix + " (advisory only, no action taken)")
    return None
