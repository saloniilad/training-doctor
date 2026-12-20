import math

import torch
import torch.nn as nn

from traindoctor import Action, Doctor, DoctorConfig, Kind
from traindoctor.checkpoint import CheckpointManager
from traindoctor.faults import Fault
from traindoctor.goodput import GoodputTracker
from traindoctor.runner import run_scenario


def _setup(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    x, y = torch.randn(64, 8), torch.randint(0, 3, (64,))
    return model, opt, x, y, nn.CrossEntropyLoss()


def _train_some(doctor, model, opt, x, y, lf, n):
    step = 0
    for _ in range(n):
        opt.zero_grad()
        loss = lf(model(x), y)
        loss.backward()
        d = doctor.inspect(model, opt, loss, step)
        assert d.action is Action.PROCEED
        opt.step(); step += 1
        doctor.commit(model, opt, step, True)
    return step


# ---- clean runs must not be disturbed -------------------------------------------------
def test_clean_runs_have_no_harmful_interventions():
    for seed in range(3):
        r = run_scenario("clean", 300, use_doctor=True, seed=seed)
        c = r.doctor["counts"]
        assert c["skipped_updates"] == 0 and c["rollbacks"] == 0 and c["lr_fixes"] == 0
        assert r.goodput["step_goodput"] == 1.0


def test_clean_run_matches_baseline_accuracy():
    a = run_scenario("a", 300, use_doctor=False)
    b = run_scenario("b", 300, use_doctor=True)
    assert abs(a.final_eval_acc - b.final_eval_acc) < 1e-6      # the doctor never touches a healthy run


# ---- guard: bad updates are skipped before they touch the weights ----------------------
def test_nan_gradient_is_skipped_and_training_recovers():
    base = run_scenario("b", 400, [Fault("nan_grad", 100)], use_doctor=False)
    doc = run_scenario("d", 400, [Fault("nan_grad", 100)], use_doctor=True)
    assert math.isnan(base.final_eval_loss) or base.final_eval_acc < 0.5
    assert math.isfinite(doc.final_eval_loss) and doc.final_eval_acc > 0.85
    assert doc.doctor["counts"]["skipped_updates"] == 1


def test_lr_blowup_restored_before_damage():
    doc = run_scenario("d", 400, [Fault("lr_blowup", 100)], use_doctor=True)
    assert doc.doctor["counts"]["lr_fixes"] == 1
    assert doc.final_eval_acc > 0.85


def test_data_stall_is_worked_around():
    f = [Fault("data_stall", 100, duration=30)]
    base = run_scenario("b", 300, f, use_doctor=False)
    doc = run_scenario("d", 300, f, use_doctor=True)
    assert doc.doctor["counts"]["stall_mitigations"] >= 1
    assert doc.goodput["time_data_wait"] < 0.6 * base.goodput["time_data_wait"]
    assert doc.goodput["wasted_rolled_back"] == 0   # no false rollback storm


# ---- rollback ------------------------------------------------------------------------------
def test_poisoned_weights_trigger_rollback_to_clean_checkpoint():
    model, opt, x, y, lf = _setup()
    doctor = Doctor(DoctorConfig(checkpoint_every=10)); doctor.start(model, opt)
    step = _train_some(doctor, model, opt, x, y, lf, 60)
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))              # simulate silent corruption
    opt.zero_grad()
    loss = lf(model(x), y); loss.backward()
    d = doctor.inspect(model, opt, loss, step)
    assert d.action is Action.ROLLBACK
    assert Kind.PARAM_NONFINITE in {f.kind for f in d.findings}
    assert d.restored_step is not None and d.restored_step <= step
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert doctor.lr_scale == 0.5
    assert opt.param_groups[0]["lr"] == 0.05 * 0.5


def test_repeated_bad_batches_escalate_to_rollback():
    model, opt, x, y, lf = _setup()
    doctor = Doctor(DoctorConfig(checkpoint_every=10, rollback_after=3)); doctor.start(model, opt)
    step = _train_some(doctor, model, opt, x, y, lf, 60)
    actions = []
    for _ in range(3):
        opt.zero_grad()
        loss = lf(model(x * 1e3), y); loss.backward()
        actions.append(doctor.inspect(model, opt, loss, step).action)
    assert actions == [Action.SKIP_UPDATE, Action.SKIP_UPDATE, Action.ROLLBACK]


def test_rollback_does_not_cause_a_storm():
    base_faults = [Fault("loss_spike", 200), Fault("grad_explode", 260), Fault("nan_grad", 320)]
    r = run_scenario("d", 500, base_faults, use_doctor=True)
    assert r.doctor["counts"]["rollbacks"] <= 2
    assert r.goodput["iterations"] < 500 * 1.1
    assert r.final_eval_acc > 0.85


def test_silent_weight_corruption_is_rolled_back_and_costs_goodput():
    b = run_scenario("b", 400, [Fault("weight_corrupt", 225)], use_doctor=False)
    d = run_scenario("d", 400, [Fault("weight_corrupt", 225)], use_doctor=True)
    assert d.doctor["counts"]["rollbacks"] == 1
    assert d.goodput["wasted_rolled_back"] > 0          # replayed work is counted as waste
    assert d.final_eval_acc > 0.85 > b.final_eval_acc + 0.3


def test_checkpoint_manager_refuses_poisoned_state(tmp_path):
    model, opt, *_ = _setup()
    cm = CheckpointManager(keep=2, disk_dir=str(tmp_path))
    assert cm.save(0, model, opt)
    with torch.no_grad():
        next(model.parameters()).fill_(float("inf"))
    assert not cm.save(1, model, opt)
    assert cm.latest().step == 0
    assert len(list(tmp_path.iterdir())) == 1


def test_observe_only_mode_never_intervenes():
    cfg = DoctorConfig(auto_recover=False)
    r = run_scenario("o", 300, [Fault("nan_grad", 100)], use_doctor=True, doctor_config=cfg)
    c = r.doctor["counts"]
    assert c["skipped_updates"] == 0 and c["rollbacks"] == 0
    assert any(e["action"] == "observe_only" for e in r.doctor["events"])


# ---- goodput accounting -----------------------------------------------------------------------
def test_goodput_marks_rolled_back_updates_as_wasted():
    t = GoodputTracker()
    for i in range(1, 11):
        t.add(update_index=i, applied=True, healthy=True, t_data=0, t_compute=1.0, t_doctor=0, t_ckpt=0)
    assert t.mark_rolled_back(6) == 4
    s = t.summary()
    assert s["productive_steps"] == 6 and s["wasted_rolled_back"] == 4
    assert abs(s["step_goodput"] - 0.6) < 1e-9


def test_doctor_beats_baseline_on_all_faults_combined():
    faults = [Fault("loss_spike", 100), Fault("grad_explode", 200), Fault("nan_grad", 300),
              Fault("lr_blowup", 400)]
    b = run_scenario("b", 600, faults, use_doctor=False)
    d = run_scenario("d", 600, faults, use_doctor=True)
    assert d.goodput["step_goodput"] > 0.95 > 0.5 > b.goodput["step_goodput"]
    assert d.final_eval_acc > 0.85 > b.final_eval_acc + 0.3
