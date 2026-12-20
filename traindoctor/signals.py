"""The per-step measurements the doctor looks at."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class StepSignals:
    step: int                 # training progress (number of applied updates so far)
    loss: float
    grad_norm: float          # global L2 norm of gradients (before the optimizer update)
    param_norm: float         # global L2 norm of weights (before the optimizer update)
    lr: float
    data_wait: float = 0.0    # seconds spent waiting for the batch
    memory_mb: Optional[float] = None
