"""Training Doctor: early failure detection, diagnosis and auto-recovery for ML training runs."""

from .config import DoctorConfig
from .doctor import Action, Decision, Doctor
from .detectors import Finding, Kind, Severity
from .signals import StepSignals

__all__ = [
    "Action", "Decision", "Doctor", "DoctorConfig",
    "Finding", "Kind", "Severity", "StepSignals",
]
__version__ = "1.0.0"
