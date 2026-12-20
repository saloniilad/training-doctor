# Training Doctor: results

All numbers are **mean ± standard deviation over 10 seeds** (10, 11, 12, 13, 14, 15, 16, 17, 18, 19), 800 steps per run. Seeds change the dataset, the model initialisation and the batch order; the injected faults fire at the same steps in every seed. 95% confidence intervals are Student-t intervals of the mean. Step goodput and accuracy are deterministic per seed; time goodput and overhead depend on the machine.

## Headline: six injected failures in one run (10 seeds)

| | No doctor | Training Doctor | 95% CI (doctor) |
|---|---|---|---|
| Step goodput | 19.3% ± 7.5% | 96.8% ± 0.0% | [96.8%, 96.9%] |
| Time goodput | 7.1% ± 4.5% | 64.4% ± 4.4% | [61.2%, 67.5%] |
| Final held-out accuracy | 25.0% ± 0.0% | 92.1% ± 3.7% | [89.4%, 94.7%] |
| Final held-out loss | NaN (NaN in 10/10 runs) | 0.253 ± 0.102 | |
| Iterations used for 800 steps of progress | 800.0 ± 0.0 | 826.0 ± 0.0 | |

Worst seed with the doctor: step goodput 96.7%, accuracy 83.0%. Worst seed without: step goodput 15.0%, accuracy 25.0%.

Doctor interventions per headline run (mean ± std): skipped updates 3.0 ± 0.0, rollbacks 1.0 ± 0.0, lr fixes 1.0 ± 0.0, stall mitigations 2.0 ± 0.0.

## One fault at a time (10 seeds)

| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) | Interventions per run | What the doctor did |
|---|---|---|---|---|---|
| loss_spike | 27.1% ± 24.7% -> 99.9% ± 0.0% | 26.3% ± 23.5% -> 73.8% ± 2.9% | 28.8% ± 6.3% -> 91.8% ± 3.4% | 1.0 ± 0.0 | skip_update |
| grad_explode | 18.9% ± 0.0% -> 99.9% ± 0.0% | 20.0% ± 11.5% -> 74.0% ± 3.4% | 25.8% ± 1.0% -> 91.8% ± 3.4% | 1.0 ± 0.0 | skip_update |
| nan_grad | 18.8% ± 0.0% -> 99.9% ± 0.0% | 20.9% ± 8.4% -> 75.3% ± 3.5% | 25.0% ± 0.0% -> 91.8% ± 3.4% | 1.1 ± 0.3 | skip_update (9/10), reuse_last_batch, skip_update (1/10) |
| data_stall | 100.0% ± 0.0% -> 100.0% ± 0.1% | 38.0% ± 4.1% -> 65.9% ± 3.8% | 91.8% ± 3.5% -> 91.7% ± 3.3% | 2.0 ± 0.0 | reuse_last_batch |
| lr_blowup | 25.5% ± 20.9% -> 100.0% ± 0.0% | 21.3% ± 20.7% -> 73.6% ± 3.1% | 25.0% ± 0.9% -> 91.8% ± 3.5% | 1.0 ± 0.0 | restore_lr |
| weight_corrupt | 26.8% ± 25.0% -> 99.9% ± 0.0% | 24.5% ± 24.8% -> 74.4% ± 3.3% | 25.6% ± 0.8% -> 91.9% ± 3.7% | 1.0 ± 0.0 | rollback |

## Cost of monitoring and false positives (clean run, no faults, 10 seeds)

- Added time per step: **0.50 ± 0.47 ms** (this toy model's step takes under 1 ms; on a real model the same absolute cost is a tiny fraction of a step).
- Accuracy with and without the doctor: 91.8% ± 3.5% vs 91.8% ± 3.5% (identical in 10/10 seeds).
- False interventions per clean run: 0.00 ± 0.00; seeds with at least one: **0/10**.
- Step goodput on clean runs: 100.0% ± 0.0%.

## Stability check

- headline (6 faults): final accuracy fell to 83.0% in the worst seed.
- loss_spike: final accuracy fell to 83.8% in the worst seed.
- grad_explode: final accuracy fell to 83.8% in the worst seed.
- nan_grad: final accuracy fell to 83.8% in the worst seed.
- data_stall: final accuracy fell to 83.5% in the worst seed.
- lr_blowup: final accuracy fell to 83.4% in the worst seed.
- weight_corrupt: final accuracy fell to 82.8% in the worst seed.
- nan_grad: the doctor did not react the same way in every seed: skip_update (9/10), reuse_last_batch, skip_update (1/10).

## What the doctor said during the headline run (seed 10)

- step 120: `loss_spike,grad_explosion` -> **skip_update**. outlier batch producing an exploding update (corrupt inputs or labels) -> skip this update so the weights are never touched
- step 224: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 250: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 336: `grad_explosion` -> **skip_update**. gradient explosion (learning rate too high or an unstable layer) -> skip this update; consider gradient clipping or a lower learning rate
- step 448: `nan_grad` -> **skip_update**. non-finite gradients from a finite loss: overflow/underflow in backward (e.g. log(0), division by zero, fp16 overflow) -> skip this update; consider gradient clipping or loss scaling
- step 560: `lr_drift` -> **restore_lr**. learning rate changed unexpectedly (scheduler bug or a bad override) -> restore the expected learning rate before the update is applied
- step 672: `param_blowup` -> **rollback**. weights are blowing up (training is diverging) -> roll back to the last good checkpoint and lower the learning rate [restored step 650, lr scale now 0.5]
