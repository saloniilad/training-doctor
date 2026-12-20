# Training Doctor: results

All numbers are **mean ± standard deviation over 10 seeds** (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 800 steps per run. Seeds change the dataset, the model initialisation, the batch order **and the fault schedule**: each seed draws its own fault steps, magnitudes (log-uniform, roughly 0.3x to 3x of the defaults) and stall length. 95% confidence intervals are Student-t intervals of the mean. Step goodput and accuracy are nearly deterministic per seed (stall detection reads wall-clock time); time goodput and overhead depend on the machine.

## Headline: six injected failures in one run (10 seeds)

| | No doctor | Training Doctor | 95% CI (doctor) |
|---|---|---|---|
| Step goodput | 23.5% ± 5.9% | 96.9% ± 2.0% | [95.4%, 98.3%] |
| Time goodput | 9.9% ± 5.5% | 64.5% ± 4.6% | [61.2%, 67.8%] |
| Final held-out accuracy | 25.0% ± 0.0% | 93.0% ± 2.2% | [91.4%, 94.6%] |
| Final held-out loss | NaN (NaN in 10/10 runs) | 0.221 ± 0.062 | |
| Iterations used for 800 steps of progress | 800.0 ± 0.0 | 826.2 ± 17.0 | |

Worst seed with the doctor: step goodput 94.1%, accuracy 88.6%. Worst seed without: step goodput 16.8%, accuracy 25.0%.

Accuracy gap vs the same seed's fault-free run (doctor, positive = faults cost accuracy): -0.4% ± 0.8%, worst seed 1.0 points.

Doctor interventions per headline run (mean ± std): skipped updates 2.9 ± 0.3, rollbacks 1.0 ± 0.0, lr fixes 1.0 ± 0.0, stall mitigations 2.0 ± 0.8.

## One fault at a time (10 seeds)

| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) | Accuracy gap vs clean run | Interventions per run | What the doctor did |
|---|---|---|---|---|---|---|
| loss_spike | 56.1% ± 24.6% -> 99.9% ± 0.0% | 50.1% ± 23.3% -> 75.6% ± 4.2% | 38.9% ± 21.5% -> 92.5% ± 1.7% | 0.1% ± 0.2% | 0.9 ± 0.3 | skip_update (9/10), nothing (1/10) |
| grad_explode | 51.7% ± 17.9% -> 99.9% ± 0.0% | 48.4% ± 20.3% -> 75.7% ± 3.9% | 24.9% ± 1.8% -> 92.6% ± 1.8% | -0.0% ± 0.2% | 1.0 ± 0.0 | skip_update |
| nan_grad | 46.8% ± 18.0% -> 99.9% ± 0.0% | 45.2% ± 18.2% -> 73.6% ± 2.0% | 25.0% ± 0.0% -> 92.5% ± 1.9% | 0.1% ± 0.2% | 1.0 ± 0.0 | skip_update |
| data_stall | 100.0% ± 0.0% -> 100.0% ± 0.0% | 42.3% ± 7.4% -> 63.1% ± 2.2% | 92.6% ± 1.7% -> 92.8% ± 2.0% | -0.3% ± 0.8% | 2.1 ± 0.3 | reuse_last_batch |
| lr_blowup | 53.5% ± 15.3% -> 100.0% ± 0.0% | 49.4% ± 19.0% -> 75.1% ± 3.2% | 24.7% ± 1.4% -> 92.6% ± 1.7% | 0.0% ± 0.0% | 1.0 ± 0.0 | restore_lr |
| weight_corrupt | 44.2% ± 20.7% -> 96.5% ± 1.7% | 38.7% ± 19.8% -> 73.7% ± 4.1% | 24.5% ± 1.5% -> 92.8% ± 2.1% | -0.3% ± 0.6% | 1.1 ± 0.3 | rollback (9/10), rollback, skip_update (1/10) |

## Cost of monitoring and false positives (clean run, no faults, 10 seeds)

- Added time per step: **0.44 ± 0.17 ms** (this toy model's step takes under 1 ms; on a real model the same absolute cost is a tiny fraction of a step).
- Accuracy with and without the doctor: 92.6% ± 1.7% vs 92.6% ± 1.7% (identical in 10/10 seeds).
- False interventions per clean run: 0.00 ± 0.00; seeds with at least one: **0/10**.
- Step goodput on clean runs: 100.0% ± 0.0%.

## Stability check

- loss_spike: the doctor did not react the same way in every seed: skip_update (9/10), nothing (1/10).
- weight_corrupt: the doctor did not react the same way in every seed: rollback (9/10), rollback, skip_update (1/10).

## What the doctor said during the headline run (seed 0)

- step 133: `param_blowup` -> **rollback**. weights are blowing up (training is diverging) -> roll back to the last good checkpoint and lower the learning rate [restored step 100, lr scale now 0.5]
- step 244: `lr_drift` -> **restore_lr**. learning rate changed unexpectedly (scheduler bug or a bad override) -> restore the expected learning rate before the update is applied
- step 300: `loss_plateau` -> **advisory**. learning has stalled or converged -> stop early, or try a learning-rate decay (advisory only, no action taken)
- step 341: `grad_explosion` -> **skip_update**. gradient explosion (learning rate too high or an unstable layer) -> skip this update; consider gradient clipping or a lower learning rate
- step 466: `nan_grad` -> **skip_update**. non-finite gradients from a finite loss: overflow/underflow in backward (e.g. log(0), division by zero, fp16 overflow) -> skip this update; consider gradient clipping or loss scaling
- step 544: `loss_spike,grad_explosion` -> **skip_update**. outlier batch producing an exploding update (corrupt inputs or labels) -> skip this update so the weights are never touched
- step 682: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 708: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 757: `loss_plateau` -> **advisory**. learning has stalled or converged -> stop early, or try a learning-rate decay (advisory only, no action taken)
