"""Reference training loop that runs a scenario with or without the doctor and
measures goodput against ground truth that is independent of the doctor."""
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .config import DoctorConfig
from .data import DataSource, make_dataset, make_mlp
from .doctor import Action, Doctor
from .faults import Fault, FaultInjector
from .goodput import GoodputTracker


@dataclass
class RunResult:
    name: str
    use_doctor: bool
    total_steps: int
    final_eval_loss: float
    final_eval_acc: float
    goodput: Dict[str, float]
    loss_trace: List[tuple] = field(default_factory=list)      # (iteration, step, loss, applied)
    fault_log: List[dict] = field(default_factory=list)
    doctor: Optional[Dict] = None


def _finite_params(model) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def run_scenario(name: str, total_steps: int = 800, faults: Sequence[Fault] = (),
                 use_doctor: bool = False, doctor_config: Optional[DoctorConfig] = None,
                 seed: int = 0, batch_size: int = 64, lr: float = 0.05) -> RunResult:
    torch.manual_seed(seed)
    (xtr, ytr), (xev, yev), dim, classes = make_dataset(seed=seed)
    model = make_mlp(dim, classes)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    injector = FaultInjector(list(faults)) if faults else None
    data = DataSource(xtr, ytr, batch_size, seed, injector)
    doctor = Doctor(doctor_config) if use_doctor else None
    if doctor:
        doctor.start(model, opt)

    tracker = GoodputTracker()
    trace: List[tuple] = []
    ema, best_ema = None, math.inf   # ground truth is independent of the doctor (see README)
    step, it, cap = 0, 0, total_steps * 6
    pc = time.perf_counter

    while step < total_steps and it < cap:
        it += 1
        # ---- data ----------------------------------------------------------------
        t0 = pc()
        x, y = data.get_batch(step, doctor.data_max_wait if doctor else None)
        t_data = pc() - t0
        if injector:
            x = injector.corrupt_batch(x, step)

        # ---- forward / backward ----------------------------------------------------
        t0 = pc()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        if injector:
            injector.after_backward(model, step)
            injector.before_update(opt, step)
        t_compute = pc() - t0
        loss_v = float(loss.detach())

        # ---- doctor ----------------------------------------------------------------
        t_doctor = t_ckpt = 0.0
        action = Action.PROCEED
        restored = None
        if doctor:
            t0 = pc()
            decision = doctor.inspect(model, opt, loss, step, data_wait=t_data)
            action, restored = decision.action, decision.restored_step
            elapsed = pc() - t0
            if action is Action.ROLLBACK:
                t_ckpt += doctor.last_restore_seconds
                elapsed -= doctor.last_restore_seconds
            t_doctor += elapsed

        # ---- apply -------------------------------------------------------------------
        applied = False
        if action is Action.PROCEED:
            t0 = pc()
            opt.step()
            t_compute += pc() - t0
            step += 1
            applied = True
        elif action is Action.ROLLBACK:
            tracker.mark_rolled_back(restored)
            step = restored

        # ---- ground-truth health (not charged to anyone's time) -------------------------
        # A step is unhealthy if loss/weights are non-finite, or the loss has regressed to
        # more than 5x the best smoothed loss reached so far (the model has been damaged).
        regressed = it > 20 and loss_v > 5.0 * best_ema and loss_v > 0.8
        healthy = math.isfinite(loss_v) and _finite_params(model) and not regressed
        if math.isfinite(loss_v) and loss_v < 1e3:
            ema = loss_v if ema is None else 0.95 * ema + 0.05 * loss_v
            if it > 20:
                best_ema = min(best_ema, ema)

        if doctor and applied:
            t0 = pc()
            t_ckpt += doctor.commit(model, opt, step, True)
            t_doctor += (pc() - t0) - (t_ckpt - (doctor.last_restore_seconds if action is Action.ROLLBACK else 0.0))

        tracker.add(update_index=step if applied else 0, applied=applied, healthy=healthy,
                    t_data=t_data, t_compute=t_compute, t_doctor=max(t_doctor, 0.0), t_ckpt=t_ckpt)
        trace.append((it, step, loss_v, applied))

    # ---- final evaluation -----------------------------------------------------------------
    with torch.no_grad():
        logits = model(xev)
        ev_loss = float(loss_fn(logits, yev))
        ev_acc = float((logits.argmax(1) == yev).float().mean()) if math.isfinite(ev_loss) else 1.0 / classes

    return RunResult(
        name=name, use_doctor=use_doctor, total_steps=total_steps,
        final_eval_loss=ev_loss, final_eval_acc=ev_acc,
        goodput=tracker.summary(), loss_trace=trace,
        fault_log=injector.log if injector else [],
        doctor=doctor.summary() if doctor else None,
    )
