# Training Doctor: results

All numbers are **mean ± standard deviation over 10 seeds** (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 800 steps per run. Seeds change the dataset, the model initialisation and the batch order; the injected faults fire at the same steps in every seed. 95% confidence intervals are Student-t intervals of the mean. Step goodput and accuracy are deterministic per seed; time goodput and overhead depend on the machine.

## Headline: six injected failures in one run (10 seeds)

| | No doctor | Training Doctor | 95% CI (doctor) |
|---|---|---|---|
| Step goodput | 18.7% ± 8.5% | 96.9% ± 0.1% | [96.8%, 96.9%] |
| Time goodput | 7.0% ± 5.0% | 64.1% ± 3.8% | [61.4%, 66.9%] |
| Final held-out accuracy | 25.0% ± 0.0% | 93.0% ± 2.0% | [91.5%, 94.4%] |
| Final held-out loss | NaN (NaN in 10/10 runs) | 0.227 ± 0.055 | |
| Iterations used for 800 steps of progress | 800.0 ± 0.0 | 825.9 ± 0.3 | |

Worst seed with the doctor: step goodput 96.7%, accuracy 89.4%. Worst seed without: step goodput 15.0%, accuracy 25.0%.

Doctor interventions per headline run (mean ± std): skipped updates 2.9 ± 0.3, rollbacks 1.0 ± 0.0, lr fixes 1.0 ± 0.0, stall mitigations 2.0 ± 0.0.

## One fault at a time (10 seeds)

| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) | Interventions per run | What the doctor did |
|---|---|---|---|---|---|
| loss_spike | 20.2% ± 4.4% -> 99.9% ± 0.0% | 17.6% ± 5.3% -> 74.2% ± 3.6% | 31.6% ± 11.0% -> 92.6% ± 1.7% | 1.0 ± 0.0 | skip_update |
| grad_explode | 18.9% ± 0.0% -> 99.9% ± 0.0% | 16.2% ± 2.6% -> 74.2% ± 2.9% | 24.1% ± 1.0% -> 92.6% ± 1.7% | 1.0 ± 0.0 | skip_update |
| nan_grad | 18.8% ± 0.0% -> 99.9% ± 0.0% | 17.9% ± 2.9% -> 75.2% ± 3.6% | 25.0% ± 0.0% -> 92.6% ± 1.7% | 1.0 ± 0.0 | skip_update |
| data_stall | 100.0% ± 0.0% -> 100.0% ± 0.0% | 37.6% ± 4.9% -> 65.9% ± 4.0% | 92.6% ± 1.7% -> 92.8% ± 2.0% | 2.0 ± 0.0 | reuse_last_batch |
| lr_blowup | 18.9% ± 0.1% -> 100.0% ± 0.0% | 16.5% ± 2.4% -> 74.4% ± 2.8% | 25.0% ± 1.6% -> 92.6% ± 1.7% | 1.0 ± 0.0 | restore_lr |
| weight_corrupt | 18.9% ± 0.0% -> 99.9% ± 0.0% | 22.2% ± 11.0% -> 75.5% ± 3.5% | 24.3% ± 1.6% -> 93.2% ± 1.7% | 1.0 ± 0.0 | rollback |

## Cost of monitoring and false positives (clean run, no faults, 10 seeds)

- Added time per step: **0.34 ± 0.20 ms** (this toy model's step takes under 1 ms; on a real model the same absolute cost is a tiny fraction of a step).
- Accuracy with and without the doctor: 92.6% ± 1.7% vs 92.6% ± 1.7% (identical in 10/10 seeds).
- False interventions per clean run: 0.00 ± 0.00; seeds with at least one: **0/10**.
- Step goodput on clean runs: 100.0% ± 0.0%.

## Stability check

- No unstable cells: no false positives on clean runs, and no seed fell below 90% step goodput or 85% accuracy with the doctor, across 10 seeds.

## What the doctor said during the headline run (seed 0)

- step 120: `loss_spike,grad_explosion` -> **skip_update**. outlier batch producing an exploding update (corrupt inputs or labels) -> skip this update so the weights are never touched
- step 224: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 250: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 336: `grad_explosion` -> **skip_update**. gradient explosion (learning rate too high or an unstable layer) -> skip this update; consider gradient clipping or a lower learning rate
- step 342: `loss_plateau` -> **advisory**. learning has stalled or converged -> stop early, or try a learning-rate decay (advisory only, no action taken)
- step 448: `nan_grad` -> **skip_update**. non-finite gradients from a finite loss: overflow/underflow in backward (e.g. log(0), division by zero, fp16 overflow) -> skip this update; consider gradient clipping or loss scaling
- step 560: `lr_drift` -> **restore_lr**. learning rate changed unexpectedly (scheduler bug or a bad override) -> restore the expected learning rate before the update is applied
- step 672: `param_blowup` -> **rollback**. weights are blowing up (training is diverging) -> roll back to the last good checkpoint and lower the learning rate [restored step 650, lr scale now 0.5]
