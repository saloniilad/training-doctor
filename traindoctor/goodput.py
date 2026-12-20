"""Goodput accounting: how much of the run's time and steps produced real progress.

Inspired by the "ML Productivity Goodput" idea: instead of asking "how fast is a step?"
ask "what fraction of the run actually moved training forward?".
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class IterRecord:
    iteration: int
    update_index: int        # which update this was (step after applying); 0 if not applied
    applied: bool
    healthy: bool            # ground truth: finite loss/weights and no divergence
    t_data: float
    t_compute: float
    t_doctor: float
    t_ckpt: float
    kept: bool = True        # becomes False when a rollback throws the update away

    @property
    def productive(self) -> bool:
        return self.applied and self.healthy and self.kept


class GoodputTracker:
    def __init__(self):
        self.records: List[IterRecord] = []

    def add(self, **kw) -> IterRecord:
        r = IterRecord(iteration=len(self.records) + 1, **kw)
        self.records.append(r)
        return r

    def mark_rolled_back(self, restored_step: int) -> int:
        """Updates after the restored checkpoint are thrown away. Returns how many."""
        n = 0
        for r in self.records:
            if r.applied and r.kept and r.update_index > restored_step:
                r.kept = False
                n += 1
        return n

    def summary(self) -> Dict[str, float]:
        rs = self.records
        total = len(rs)
        prod = [r for r in rs if r.productive]
        skipped = sum(1 for r in rs if not r.applied and r.kept)
        rolled = sum(1 for r in rs if r.applied and not r.kept)
        unhealthy = sum(1 for r in rs if r.applied and r.kept and not r.healthy)
        t_prod = sum(r.t_compute for r in prod)
        t_wasted = sum(r.t_compute for r in rs if not r.productive)
        t_data = sum(r.t_data for r in rs)
        t_doc = sum(r.t_doctor for r in rs)
        t_ck = sum(r.t_ckpt for r in rs)
        wall = t_prod + t_wasted + t_data + t_doc + t_ck
        return {
            "iterations": total,
            "productive_steps": len(prod),
            "wasted_unhealthy": unhealthy,
            "wasted_rolled_back": rolled,
            "wasted_skipped": skipped,
            "step_goodput": len(prod) / total if total else 0.0,
            "time_productive": t_prod,
            "time_wasted_compute": t_wasted,
            "time_data_wait": t_data,
            "time_doctor": t_doc,
            "time_checkpoint": t_ck,
            "time_total": wall,
            "time_goodput": t_prod / wall if wall else 0.0,
        }
