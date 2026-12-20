"""How to add the doctor to YOUR OWN PyTorch training loop (about 8 extra lines).

    python examples/custom_loop.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from traindoctor import Action, Doctor, DoctorConfig

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 4))
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
loss_fn = nn.CrossEntropyLoss()
X, Y = torch.randn(4096, 20), torch.randint(0, 4, (4096,))

doctor = Doctor(DoctorConfig(checkpoint_every=50))        # 1. create
doctor.start(model, opt)                                  # 2. take the first checkpoint

step, total = 0, 500
injected = False
while step < total:
    t0 = time.perf_counter()
    idx = torch.randint(0, 4096, (64,))
    x, y = X[idx], Y[idx]
    data_wait = time.perf_counter() - t0

    if step == 200 and not injected:                      # <- simulate ONE corrupted batch
        x, injected = x * 1e4, True

    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()

    d = doctor.inspect(model, opt, loss, step, data_wait)  # 3. ask the doctor BEFORE the update
    if d.action is Action.PROCEED:
        opt.step(); step += 1
        doctor.commit(model, opt, step, applied=True)      # 4. tell it the update happened
    elif d.action is Action.ROLLBACK:
        step = d.restored_step                             # weights + optimizer already restored
    # Action.SKIP_UPDATE: simply don't call opt.step()
    if d.diagnosis and d.findings:
        print(f"step {step}: {d.action.value}: {d.diagnosis}")

print("done:", doctor.summary()["counts"])
