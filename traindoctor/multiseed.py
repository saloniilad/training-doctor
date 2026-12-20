"""Multi-seed statistics: aggregate per-seed results into mean, std and a 95% confidence interval.

Pure Python (no torch, no numpy), so it is cheap to import and easy to test.

Conventions
- std is the *sample* standard deviation (n-1), the usual choice for a handful of seeds.
- ci95 is the half-width of a two-sided 95% Student-t interval of the mean: mean +/- ci95.
- Non-finite values (e.g. the NaN final loss of a run with no doctor) are excluded from
  mean/std and counted in n_nan, so one NaN run cannot silently turn a whole row into NaN.
- Non-finite results in the output are None, so results.json is valid JSON.
"""
import math
import statistics
from collections import Counter
from typing import Dict, Iterable, List, Optional

# two-sided 95% critical values of Student's t, by degrees of freedom
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
         16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}

COUNT_KEYS = ("skipped_updates", "rollbacks", "lr_fixes", "stall_mitigations", "checkpoints")


def t_crit(df: int) -> float:
    """95% two-sided t critical value. Between table entries the next lower df is used
    (slightly conservative); beyond df=30 the normal value 1.96 is used."""
    if df < 1:
        return float("nan")
    if df > 30:
        return 1.96
    return _T975[max(k for k in _T975 if k <= df)]


def aggregate(values: Iterable[float]) -> Dict[str, Optional[float]]:
    vals = [float(v) for v in values]
    fin = [v for v in vals if math.isfinite(v)]
    n = len(fin)
    mean = statistics.fmean(fin) if n else None
    std = statistics.stdev(fin) if n > 1 else (0.0 if n == 1 else None)
    ci = t_crit(n - 1) * std / math.sqrt(n) if n > 1 else None
    return {"mean": mean, "std": std, "ci95": ci, "n": n, "n_total": len(vals),
            "n_nan": len(vals) - n,
            "min": min(fin) if n else None, "max": max(fin) if n else None}


def record(r) -> Dict[str, float]:
    """Flatten one RunResult into the numbers we aggregate across seeds."""
    g = r.goodput
    c = r.doctor["counts"] if r.doctor else dict.fromkeys(COUNT_KEYS, 0)
    rec = {"step_goodput": g["step_goodput"], "time_goodput": g["time_goodput"],
           "acc": r.final_eval_acc, "loss": r.final_eval_loss, "iterations": g["iterations"]}
    rec.update({k: c[k] for k in COUNT_KEYS})
    # everything the doctor *did* to the run (checkpoints are bookkeeping, not an intervention)
    rec["interventions"] = c["skipped_updates"] + c["rollbacks"] + c["lr_fixes"] + c["stall_mitigations"]
    return rec


def aggregate_records(recs: List[Dict[str, float]]) -> Dict[str, Dict]:
    return {k: aggregate([r[k] for r in recs]) for k in recs[0]}


def action_label(actions_per_seed: List[List[str]]) -> str:
    """'skip_update' if every seed agreed, otherwise 'skip_update (7/8), nothing (1/8)'."""
    labels = [", ".join(sorted(set(a))) or "nothing" for a in actions_per_seed]
    cnt = Counter(labels).most_common()
    if len(cnt) == 1:
        return cnt[0][0]
    return ", ".join(f"{k} ({v}/{len(labels)})" for k, v in cnt)


# ---------------------------------------------------------------- formatting
def fmt(a: Dict, pct: bool = True, digits: int = 1) -> str:
    """'96.9% ± 1.2%'  (or '0.190 ± 0.021' when pct=False)."""
    if a["mean"] is None:
        return "NaN"
    if pct:
        return f"{a['mean'] * 100:.{digits}f}% ± {a['std'] * 100:.{digits}f}%"
    return f"{a['mean']:.{digits}f} ± {a['std']:.{digits}f}"


def fmt_ci(a: Dict, digits: int = 1) -> str:
    if a["mean"] is None or a["ci95"] is None:
        return "n/a"
    lo, hi = (a["mean"] - a["ci95"]) * 100, (a["mean"] + a["ci95"]) * 100
    return f"[{max(lo, 0):.{digits}f}%, {min(hi, 100):.{digits}f}%]"


def nan_note(a: Dict) -> str:
    return f" (NaN in {a['n_nan']}/{a['n_total']} runs)" if a["n_nan"] else ""