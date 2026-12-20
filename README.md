# Training Doctor

**Early failure detection, diagnosis and automatic recovery for ML training runs, with goodput measurement.**

Long training runs fail quietly: a NaN sneaks into the weights, one corrupt batch blows up the loss, a
scheduler bug multiplies the learning rate, the data loader stalls. Without monitoring you find out hours
later and the compute is wasted. Training Doctor watches the run, catches these failures **before they
damage the model**, explains the likely cause, and fixes what it safely can. It also measures **goodput**
(the share of the run that produced real progress) so the benefit is a number, not a feeling.

![headline](results/headline.png)

## Results (reproduce with one command)

Same model, same data, same injected faults, with and without the doctor. Six failures are injected into one
800-step run (corrupt batch, slow data loader, exploding gradients, NaN gradients, learning-rate bug, silent
weight corruption).

| | No doctor | Training Doctor |
|---|---|---|
| Step goodput (iterations that made real progress) | 15.1% | **96.9%** |
| Final held-out accuracy | 25.0% (chance) | **94.6%** |
| Final held-out loss | NaN | finite |

One fault at a time (`results/scorecard.png`, `results/summary.md`):

| Fault | Step goodput | Final accuracy | What the doctor did |
|---|---|---|---|
| loss_spike (corrupt batch) | 20% -> 100% | 27% -> 93% | skipped the update |
| grad_explode | 19% -> 100% | 25% -> 93% | skipped the update |
| nan_grad | 19% -> 100% | 25% -> 93% | skipped the update |
| data_stall (40 slow fetches) | time goodput 34% -> 60% | 93% -> 94% | stopped waiting, reused last batch |
| lr_blowup (scheduler bug) | 19% -> 100% | 27% -> 93% | restored the learning rate |
| weight_corrupt (silent) | 19% -> 100% | 25% -> 94% | rolled back to the last good checkpoint |

On a clean run with no faults the doctor made **zero** interventions and gave identical accuracy.
Numbers vary slightly by machine (timings) and seed; the step-goodput and accuracy numbers are deterministic for a seed.

### Honest caveats
- This is a small synthetic classification task (an MLP on Gaussian clusters) so it runs in seconds on a laptop.
  The fault types are injected on purpose; real failures are messier.
- **Monitoring is not free.** It costs roughly 0.2 to 0.5 ms per step depending on the machine. This toy step takes under 1 ms, so that looks
  large (it is why *time* goodput with the doctor is below 100% even in healthy runs). The cost is roughly
  constant per step, so it is a tiny fraction for realistic model sizes, but I have not measured that on a large model.
- The "no doctor" baseline is deliberately naive (no checks at all). Gradient clipping or a simple `isnan` check
  would also stop some of these faults. The doctor's value is unifying detection, diagnosis, recovery and
  measurement in one tool.
- Thresholds were tuned on this toy task. See `traindoctor/config.py`.

## How it works

```
 training loop                        Training Doctor
 -------------                        ---------------
 batch -> forward -> loss             collect signals every step:
        -> backward  ───────────────▶   loss, grad norm, weight norm, lr, data wait, memory
                                      detect   (robust rolling statistics + hard numerical checks)
                                      diagnose (findings -> likely cause + suggested fix)
                                      decide:  PROCEED | SKIP_UPDATE | ROLLBACK
 optimizer.step() only if PROCEED ◀──
 after the update ──────────────────▶ commit: learn "normal", save a checkpoint after a calm stretch
```

The key design choice is the **guard**: the doctor inspects the step *after backward but before
`optimizer.step()`*, so a bad batch or a NaN gradient is skipped and never touches the weights. Rollback is
only needed when damage already happened.

| Signal | Detection rule | Action |
|---|---|---|
| NaN/Inf loss or gradients | direct finite check | skip the update |
| Loss spike | robust z-score (median/MAD) above recent healthy window AND >1.5x median | skip the update |
| Gradient explosion | robust z-score AND >5x median | skip the update |
| Weights NaN/Inf or blowing up | finite check; z-score AND >3x median | roll back to last good checkpoint, halve the LR |
| Learning rate jumped up | LR > 2x the expected value | restore the LR before the update |
| Data loader stall | wait time z-score AND >4x median AND >5 ms | stop waiting, reuse the last batch, probe again later |
| Vanishing gradients, loss plateau, memory growth | slow-trend checks | advisory only, no action |

Details that matter for correctness (each one came from a bug found while testing):
- Anomalous steps are **never** added to the "normal" baseline, so a failure can't redefine normal.
- After a rollback the baseline is reset. Otherwise the restored (earlier, higher-loss) model looks "abnormal"
  against the old baseline and the doctor rolls back in a loop.
- Steps trained on a repeated cached batch (during a stall) are not used to learn the baseline.
- Checkpoints refuse to save non-finite weights, and if rolling back to the same checkpoint keeps failing, the
  doctor falls back to an older one.
- 3 flagged iterations in a row escalate from "skip" to "rollback".

### Goodput
Every iteration is labelled **productive** only if the update was applied, the model was healthy afterwards, and
the update was not later thrown away by a rollback. Skipped updates, replayed work after a rollback, and
steps that damaged the model all count as waste.

`step goodput = productive iterations / all iterations` (deterministic)
`time goodput = productive compute time / total wall time` (includes data waits, checkpointing and doctor overhead)

"Healthy" is decided by a ground-truth check in `runner.py` that is independent of the doctor (finite loss and
weights, and loss not regressed to >5x the best smoothed loss).

## Run it

Requires Python 3.9+.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m traindoctor.demo        # full benchmark, writes ./results (about 1 minute)
python -m pytest -q               # 25 tests
python examples/custom_loop.py    # the doctor inside your own training loop
```

## Use it in your own PyTorch loop

```python
from traindoctor import Doctor, DoctorConfig, Action

doctor = Doctor(DoctorConfig(checkpoint_every=100))
doctor.start(model, optimizer)                      # first checkpoint

step = 0
while step < total_steps:
    ...                                             # get batch, forward, loss
    optimizer.zero_grad(); loss.backward()

    d = doctor.inspect(model, optimizer, loss, step, data_wait)   # BEFORE the update
    if d.action is Action.PROCEED:
        optimizer.step(); step += 1
        doctor.commit(model, optimizer, step, applied=True)
    elif d.action is Action.ROLLBACK:
        step = d.restored_step                      # weights + optimizer already restored
    # SKIP_UPDATE: just don't call optimizer.step()

    if d.findings: print(d.diagnosis)
```

- `DoctorConfig(auto_recover=False)` runs in **observe-only** mode: it reports findings but never intervenes.
- Using an LR scheduler? Pass `Doctor(lr_fn=lambda step: ...)` so legitimate LR changes aren't flagged
  (or set `check_lr_drift=False`). Only LR *increases* above 2x expected are flagged.
- Set `ckpt_dir="checkpoints/"` to also write checkpoints to disk.

## Project layout

```
traindoctor/
  config.py       every threshold in one place
  stats.py        rolling median/MAD helpers
  detectors.py    signals -> findings (pure Python)
  diagnosis.py    findings -> likely cause + suggested fix
  doctor.py       the inspect / commit API and the recovery policy
  checkpoint.py   in-memory (+ optional disk) checkpoints that refuse poisoned state
  goodput.py      goodput accounting
  faults.py       fault injector (chaos engineering for training)
  data.py         synthetic dataset, model, slow-able data source
  runner.py       reference training loop used by the benchmark
  report.py       plots + markdown summary
  demo.py         `python -m traindoctor.demo`
tests/            25 tests: detectors, recovery, rollback safety, goodput accounting
examples/         custom_loop.py
results/          headline.png, scorecard.png, summary.md, results.json
```

## Limitations and ideas for next steps
- Single process. Multi-GPU / distributed runs (per-rank signals, straggler detection) are the natural extension.
- Rollback loses the work since the last checkpoint; the checkpoint interval is a goodput trade-off worth sweeping.
- Mixed-precision loss-scale awareness, and an optional "skip + clip" policy, are not implemented.
- Detectors are statistical rules. A learned detector trained on logged failures could replace or complement them.
- A run-level dashboard (live plots) would make the demo more visual.

## Inspiration
The framing (isolate failures, test with injected faults, measure goodput) follows public work on large-scale training:
- Decoupled DiLoCo, Google DeepMind: https://deepmind.google/blog/decoupled-diloco
- ML Productivity Goodput, "Machine Learning Fleet Efficiency": https://arxiv.org/abs/2502.06982
- Co-designing and training Olmo on Cloud TPUs (training-run time breakdown, restarts): https://cloud.google.com/blog/products/ai-machine-learning/co-designing-the-next-olmo-model-on-google-cloud-tpus

This project is an independent, small-scale implementation of those ideas, not affiliated with or derived from Google's code.
