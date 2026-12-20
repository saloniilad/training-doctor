"""Small robust-statistics helpers (pure Python, no torch)."""
import math
import statistics
from collections import deque


def finite(x) -> bool:
    return x is not None and math.isfinite(x)


class RobustWindow:
    """Rolling window of recent *healthy* values with median / MAD based z-scores.

    Median and MAD are used instead of mean and std so that a single outlier
    does not distort the notion of "normal".
    """

    def __init__(self, size: int = 50, min_samples: int = 20, rel_floor: float = 0.05,
                 abs_floor: float = 1e-12):
        self.values = deque(maxlen=size)
        self._cache = None            # (median, sigma), recomputed only when values change
        self.min_samples = min_samples
        self.rel_floor = rel_floor
        self.abs_floor = abs_floor

    def __len__(self):
        return len(self.values)

    def ready(self) -> bool:
        return len(self.values) >= self.min_samples

    def add(self, x: float) -> None:
        if finite(x):
            self.values.append(x)
            self._cache = None

    def _stats(self):
        if self._cache is None:
            med = statistics.median(self.values)
            mad = statistics.median([abs(v - med) for v in self.values])
            # floor the spread so very stable signals don't create a hair-trigger
            sig = max(1.4826 * mad, self.rel_floor * abs(med), self.abs_floor)
            self._cache = (med, sig)
        return self._cache

    def median(self) -> float:
        return self._stats()[0]

    def sigma(self) -> float:
        return self._stats()[1]

    def zscore(self, x: float) -> float:
        return (x - self.median()) / self.sigma()
