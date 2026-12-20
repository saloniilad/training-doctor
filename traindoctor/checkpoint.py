"""Checkpoints kept in memory (and optionally on disk). Poisoned state is never saved."""
import copy
import os
from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class Checkpoint:
    step: int
    model_state: dict
    opt_state: dict


def _all_finite(state: dict) -> bool:
    for v in state.values():
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
            return False
    return True


class CheckpointManager:
    def __init__(self, keep: int = 3, disk_dir: Optional[str] = None):
        self.keep = max(1, keep)
        self.disk_dir = disk_dir
        self._ckpts: List[Checkpoint] = []
        if disk_dir:
            os.makedirs(disk_dir, exist_ok=True)

    def __len__(self):
        return len(self._ckpts)

    def latest(self) -> Checkpoint:
        return self._ckpts[-1]

    def drop_latest(self) -> None:
        """Discard the newest checkpoint (used when rolling back to it keeps failing)."""
        if len(self._ckpts) > 1:
            self._ckpts.pop()

    def save(self, step: int, model, optimizer) -> bool:
        model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if not _all_finite(model_state):
            return False      # refuse to checkpoint a poisoned model
        ck = Checkpoint(step, model_state, copy.deepcopy(optimizer.state_dict()))
        self._ckpts.append(ck)
        del self._ckpts[:-self.keep]
        if self.disk_dir:
            torch.save({"step": step, "model": ck.model_state, "optimizer": ck.opt_state},
                       os.path.join(self.disk_dir, f"ckpt_step{step:07d}.pt"))
            files = sorted(f for f in os.listdir(self.disk_dir) if f.startswith("ckpt_step"))
            for old in files[:-self.keep]:
                os.remove(os.path.join(self.disk_dir, old))
        return True

    def restore(self, ck: Checkpoint, model, optimizer) -> None:
        model.load_state_dict(ck.model_state)
        optimizer.load_state_dict(copy.deepcopy(ck.opt_state))
