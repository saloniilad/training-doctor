# Training Doctor

**Early failure detection, diagnosis and automatic recovery for ML training runs, with goodput measurement.**

Long training runs fail quietly: a NaN sneaks into the weights, one corrupt batch blows up the loss, a
scheduler bug multiplies the learning rate, the data loader stalls. Without monitoring you find out hours
later and the compute is wasted. Training Doctor watches the run, catches these failures **before they
damage the model**, explains the likely cause, and fixes what it safely can. It also measures **goodput**
(the share of the run that produced real progress) so the benefit is a number, not a feeling.

![headline](results/headline.png)

## Results (reproduce with one command)

Same model, same data, same injected faults, with and without the doctor. Every number below is
**mean ± standard deviation over 10 seeds** (seeds 0-9; seeds change the dataset, the model initialisation and
the batch order). Six failures are injected into one 800-step run (corrupt batch, slow data loader, exploding
gradients, NaN gradients, learning-rate bug, silent weight corruption). Full tables with 95% confidence
intervals are in `results/summary.md`; raw per-seed data is in `results/results.json`.

| | No doctor | Training Doctor |
|---|---|---|
| Step goodput (iterations that made real progress) | 18.7% ± 8.5% | **96.9% ± 0.1%** |
| Time goodput | 7.0% ± 5.0% | 64.1% ± 3.8% |
| Final held-out accuracy | 25.0% ± 0.0% (chance) | **93.0% ± 2.0%** |
| Final held-out loss | NaN in 10/10 runs | 0.227 ± 0.055 |

One fault at a time (`results/scorecard.png`):

| Fault | Step goodput | Final accuracy | What the doctor did |
|---|---|---|---|
| loss_spike (corrupt batch) | 20.2% ± 4.4% -> 99.9% ± 0.0% | 31.6% ± 11.0% -> 92.6% ± 1.7% | skipped the update |
| grad_explode | 18.9% ± 0.0% -> 99.9% ± 0.0% | 24.1% ± 1.0% -> 92.6% ± 1.7% | skipped the update |
| nan_grad | 18.8% ± 0.0% -> 99.9% ± 0.0% | 25.0% ± 0.0% -> 92.6% ± 1.7% | skipped the update |
| data_stall (40 slow fetches) | time goodput 37.6% ± 4.9% -> 65.9% ± 4.0% | 92.6% ± 1.7% -> 92.8% ± 2.0% | stopped waiting, reused last batch |
| lr_blowup (scheduler bug) | 18.9% ± 0.1% -> 100.0% ± 0.0% | 25.0% ± 1.6% -> 92.6% ± 1.7% | restored the learning rate |
| weight_corrupt (silent) | 18.9% ± 0.0% -> 99.9% ± 0.0% | 24.3% ± 1.6% -> 93.2% ± 1.7% | rolled back to the last good checkpoint |

On clean runs with no faults the doctor made **zero** interventions in 10/10 seeds and gave identical accuracy to
the run without it. Monitoring overhead was 0.34 ± 0.20 ms per step.

### Tuning and held-out validation
The first 10-seed run exposed two false positives: on seeds 4 and 5 a clean run triggered one `loss_spike`
skip (loss 3.7x and 5.1x the median, with the gradient only about 2x its median, so an ordinary hard batch on an
already-converged model). The ratio gate was too loose (`loss_spike_ratio` 1.5), so it was raised to 8. To avoid
tuning and scoring on the same seeds, the fix was then validated on **10 unseen seeds (10-19, `results_heldout/`)**:
0/10 false interventions on clean runs, clean accuracy identical in 10/10 seeds, doctor step goodput
96.8% ± 0.0% and accuracy 92.1% ± 3.7% on the six-fault run.

### Randomized fault schedules (robustness check)
`--randomize-faults` gives each seed its own fault steps, magnitudes (log-uniform, roughly 0.3x to 3x of the defaults)
and stall length (`results_random/`, 10 seeds):

| | No doctor | Training Doctor |
|---|---|---|
| Step goodput | 23.5% ± 5.9% | **96.9% ± 2.0%** (worst seed 94.1%) |
| Final held-out accuracy | 25.0% ± 0.0% | **93.0% ± 2.2%** |
| Accuracy vs the same seed's fault-free run | | -0.4 ± 0.8 points |

The conclusions hold: faults cost no measurable accuracy with the doctor, and clean runs are unchanged. Two things
the fixed schedule hid:
- **Rollback cost depends on where the fault lands in the checkpoint interval.** Silent weight corruption gave 96.5% ± 1.7%
  step goodput (vs 99.9% on the fixed schedule, whose fault sat on a checkpoint). Goodput fell from 99.6% to 94.6% as the
  fault moved from 2 to 45 steps past a checkpoint, as replayed work predicts. `checkpoint_every` is a real goodput trade-off.
- **A mild corrupt batch (about x400) can slip under the 8x loss-spike gate.** It happened in 1 of 10 seeds, and that
  run without the doctor was also unharmed (92.5% accuracy). No damaging spike was missed in 10 seeds, but this is a small sample.

### Honest caveats
- This is a small synthetic classification task (an MLP on Gaussian clusters) so it runs in seconds on a laptop.
  The fault types are injected on purpose; real failures are messier.
- **The fixed-schedule spread is small partly by construction.** By default the faults fire at the same steps with the
  same magnitudes in every seed. The randomized run above removes that.
- **Accuracy spread is mostly dataset difficulty.** Seeds differ in how hard the data is; compare the doctor's accuracy
  with the same seed's fault-free run (`summary.md` reports this gap) rather than across seeds.
- **Monitoring is not free.** It costs roughly 0.3 to 0.5 ms per step on this machine and the estimate is noisy. This toy
  step takes under 1 ms, so that looks large (it is why *time* goodput with the doctor is below 100% even in healthy
  runs). The cost is roughly constant per step, so it is a tiny fraction for realistic model sizes, but I have not
  measured that on a large model.
- Step goodput and accuracy are nearly deterministic per seed, but stall detection reads wall-clock time, so a run can
  occasionally differ (in the held-out set, one `nan_grad` run also triggered a stall mitigation). Time goodput and
  overhead depend on the machine.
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
| Loss spike | robust z-score (median/MAD) above recent healthy window AND >8x median | skip the update |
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

`step goodput = productive iterations / all iterations`
`time goodput = productive compute time / total wall time` (includes data waits, checkpointing and doctor overhead)

"Healthy" is decided by a ground-truth check in `runner.py` that is independent of the doctor (finite loss and
weights, and loss not regressed to >5x the best smoothed loss).

### Statistics
`traindoctor/multiseed.py` aggregates per-seed results: mean, sample standard deviation (n-1) and a 95% Student-t
confidence interval of the mean. Non-finite values (e.g. the NaN loss of a run with no doctor) are excluded from the
mean and counted separately. `summary.md` also has a **stability check** that flags false interventions on clean runs,
seeds with step goodput below 90%, seeds where faults cost more than 5 accuracy points versus the same seed's
fault-free run, and faults where the doctor did not react the same way in every seed.

## Run it

Requires Python 3.9+.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m traindoctor.demo                          # multi-seed benchmark (8 seeds), writes ./results
python -m traindoctor.demo --seeds 10               # more seeds = tighter intervals (~4 minutes)
python -m traindoctor.demo --seed 10 --seeds 10 --out results_heldout   # unseen seeds 10-19
python -m traindoctor.demo --seeds 10 --randomize-faults --out results_random   # random fault schedule per seed
python -m pytest -q                                 # 37 tests
python examples/custom_loop.py                      # the doctor inside your own training loop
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
  multiseed.py    mean / std / 95% CI aggregation across seeds
  detectors.py    signals -> findings (pure Python)
  diagnosis.py    findings -> likely cause + suggested fix
  doctor.py       the inspect / commit API and the recovery policy
  checkpoint.py   in-memory (+ optional disk) checkpoints that refuse poisoned state
  goodput.py      goodput accounting
  faults.py       fault injector (chaos engineering for training), fixed and randomized schedules
  data.py         synthetic dataset, model, slow-able data source
  runner.py       reference training loop used by the benchmark
  report.py       multi-seed plots (error bars) + markdown summary + stability check
  demo.py         `python -m traindoctor.demo`
tests/            37 tests: detectors, recovery, rollback safety, goodput accounting, aggregation maths, fault schedules
examples/         custom_loop.py
results/          headline.png, scorecard.png, summary.md, results.json   (seeds 0-9)
results_heldout/  same files for unseen seeds 10-19
results_random/   same files with a randomized fault schedule per seed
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