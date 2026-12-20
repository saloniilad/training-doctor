import math

import pytest

from traindoctor.multiseed import (action_label, aggregate, aggregate_records, fmt, fmt_ci,
                                   nan_note, record, t_crit)
from traindoctor.runner import run_scenario


def test_aggregate_mean_std_ci():
    a = aggregate([1.0, 2.0, 3.0])
    assert a["mean"] == 2.0 and a["std"] == pytest.approx(1.0)          # sample std (n-1)
    assert a["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert a["n"] == 3 and a["n_nan"] == 0 and a["min"] == 1.0 and a["max"] == 3.0


def test_aggregate_excludes_nan_and_counts_it():
    a = aggregate([1.0, float("nan"), 3.0])
    assert a["mean"] == 2.0 and a["n"] == 2 and a["n_nan"] == 1 and a["n_total"] == 3
    assert nan_note(a) == " (NaN in 1/3 runs)"


def test_aggregate_all_nan_and_single_value():
    a = aggregate([float("nan")] * 3)
    assert a["mean"] is None and fmt(a) == "NaN"
    one = aggregate([0.5])
    assert one["mean"] == 0.5 and one["std"] == 0.0 and one["ci95"] is None


def test_t_crit_table_and_limits():
    assert t_crit(1) == pytest.approx(12.706) and t_crit(7) == pytest.approx(2.365)
    assert t_crit(100) == pytest.approx(1.96) and math.isnan(t_crit(0))


def test_formatting():
    a = aggregate([0.95, 0.97, 0.99])
    assert fmt(a) == "97.0% ± 2.0%"
    assert fmt(a, pct=False, digits=2) == "0.97 ± 0.02"
    assert fmt_ci(aggregate([0.99, 1.0, 1.0])).endswith("100.0%]")      # CI is capped at 100%


def test_action_label_flags_disagreement():
    assert action_label([["skip_update"]] * 4) == "skip_update"
    s = action_label([["skip_update"]] * 3 + [[]])
    assert "skip_update (3/4)" in s and "nothing (1/4)" in s


def test_record_and_aggregate_over_seeds():
    recs = [record(run_scenario("c", 120, use_doctor=True, seed=s)) for s in range(3)]
    agg = aggregate_records(recs)
    assert agg["step_goodput"]["mean"] == 1.0 and agg["interventions"]["max"] == 0   # clean: no false positives
    assert agg["step_goodput"]["n"] == 3