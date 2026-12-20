"""A small synthetic classification task so the demo runs in seconds on any laptop."""
import time

import torch
import torch.nn as nn


def make_dataset(n_train=4096, n_eval=1024, dim=20, classes=4, noise=1.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(classes, dim, generator=g)

    def draw(n):
        y = torch.randint(0, classes, (n,), generator=g)
        return centers[y] + noise * torch.randn(n, dim, generator=g), y

    return draw(n_train), draw(n_eval), dim, classes


def make_mlp(dim, classes, hidden=64):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, classes))


class DataSource:
    """Mini-batch source whose fetch can be slowed down by the fault injector and
    abandoned after `max_wait` seconds (falling back to the previous batch)."""

    def __init__(self, x, y, batch_size=64, seed=0, injector=None):
        self.x, self.y, self.bs = x, y, batch_size
        self.g = torch.Generator().manual_seed(seed + 1)
        self.injector = injector
        self._cache = None

    def get_batch(self, step, max_wait=None):
        stall = self.injector.stall_seconds(step) if self.injector else 0.0
        if stall > 0:
            if max_wait is not None and max_wait < stall and self._cache is not None:
                time.sleep(max_wait)
                return self._cache
            time.sleep(stall)
        idx = torch.randint(0, self.x.shape[0], (self.bs,), generator=self.g)
        self._cache = (self.x[idx], self.y[idx])
        return self._cache
