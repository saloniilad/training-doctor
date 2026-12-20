import random

from traindoctor.faults import (FAULT_KINDS, FAULT_RANGES, STALL_DURATION, Fault, FaultInjector,
                                random_combined, random_single)


def test_combined_has_every_fault_once_and_is_spaced_out():
    for seed in range(50):
        fs = random_combined(800, random.Random(seed))
        assert sorted(f.kind for f in fs) == sorted(FAULT_KINDS)
        steps = sorted(f.step for f in fs)
        assert steps[0] >= 0.12 * 800 and steps[-1] <= 0.90 * 800
        assert min(b - a for a, b in zip(steps, steps[1:])) >= 30      # never piled up


def test_magnitudes_and_stall_length_stay_in_range():
    for seed in range(50):
        for f in random_combined(800, random.Random(seed)):
            if f.kind in FAULT_RANGES:
                lo, hi = FAULT_RANGES[f.kind]
                assert lo <= f.magnitude <= hi
            else:
                assert f.magnitude is None              # nan_grad has no magnitude
            if f.kind == "data_stall":
                assert STALL_DURATION[0] <= f.duration <= STALL_DURATION[1]


def test_same_rng_seed_gives_same_schedule_and_different_seeds_differ():
    a = random_combined(800, random.Random(3))
    assert a == random_combined(800, random.Random(3))
    assert a != random_combined(800, random.Random(4))


def test_single_fault_lands_in_the_middle_of_the_run():
    for seed in range(50):
        f = random_single("nan_grad", 800, random.Random(seed))
        assert 120 <= f.step <= 680


def test_injector_accepts_random_schedule():
    FaultInjector(random_combined(800, random.Random(0)))       # all kinds valid