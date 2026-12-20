import random

from traindoctor.config import DoctorConfig
from traindoctor.detectors import Detectors, Kind
from traindoctor.signals import StepSignals


def sig(step, loss=0.5, grad=1.0, param=10.0, lr=0.05, wait=0.0001):
    return StepSignals(step=step, loss=loss, grad_norm=grad, param_norm=param, lr=lr, data_wait=wait)


def warmed(n=40, seed=0):
    d, rng = Detectors(DoctorConfig()), random.Random(seed)
    for i in range(n):
        d.observe(sig(i, loss=0.5 + rng.uniform(-0.05, 0.05), grad=1 + rng.uniform(-0.1, 0.1),
                      param=10 + rng.uniform(-0.1, 0.1), wait=0.0001 + rng.uniform(0, 0.00005)))
    return d


def kinds(findings):
    return {f.kind for f in findings}


def test_nan_loss_detected_even_without_baseline():
    d = Detectors(DoctorConfig())
    assert Kind.NAN_LOSS in kinds(d.check(sig(0, loss=float("nan")), 0.05))


def test_nan_grad_and_nonfinite_params():
    d = Detectors(DoctorConfig())
    k = kinds(d.check(sig(0, grad=float("inf"), param=float("nan")), 0.05))
    assert {Kind.NAN_GRAD, Kind.PARAM_NONFINITE} <= k


def test_normal_noise_is_not_flagged():
    d, rng = warmed(), random.Random(1)
    for i in range(200):
        f = d.check(sig(100 + i, loss=0.5 + rng.uniform(-0.05, 0.05), grad=1 + rng.uniform(-0.1, 0.1),
                        param=10 + rng.uniform(-0.1, 0.1)), 0.05)
        assert not f


def test_loss_spike():
    assert Kind.LOSS_SPIKE in kinds(warmed().check(sig(50, loss=5.0), 0.05))


def test_grad_explosion():
    assert Kind.GRAD_EXPLOSION in kinds(warmed().check(sig(50, grad=500.0), 0.05))


def test_param_blowup_is_critical():
    assert Kind.PARAM_BLOWUP in kinds(warmed().check(sig(50, param=100.0), 0.05))


def test_data_stall():
    assert Kind.DATA_STALL in kinds(warmed().check(sig(50, wait=0.05), 0.05))


def test_short_waits_ignored():
    assert Kind.DATA_STALL not in kinds(warmed().check(sig(50, wait=0.003), 0.05))


def test_lr_drift_only_flags_increases():
    d = warmed()
    assert Kind.LR_DRIFT in kinds(d.check(sig(50, lr=2.0), 0.05))
    assert Kind.LR_DRIFT not in kinds(d.check(sig(51, lr=0.001), 0.05))


def test_vanishing_gradients_advisory():
    d = Detectors(DoctorConfig())
    for i in range(40):
        d.observe(sig(i, grad=1e-9))
    assert Kind.GRAD_VANISHING in kinds(d.check(sig(40, grad=1e-9), 0.05))


def test_anomalies_do_not_poison_baseline():
    d = warmed()
    med_before = d.loss.median()
    # a caller that (correctly) never observes the anomalous step leaves the baseline intact
    d.check(sig(50, loss=100.0), 0.05)
    assert d.loss.median() == med_before


def test_reset_baselines_disables_statistical_checks_until_relearned():
    d = warmed()
    d.reset_baselines()
    assert Kind.LOSS_SPIKE not in kinds(d.check(sig(50, loss=5.0), 0.05))
    assert Kind.NAN_LOSS in kinds(d.check(sig(50, loss=float("nan")), 0.05))   # hard checks stay on
