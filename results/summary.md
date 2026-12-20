# Training Doctor: results

## Headline: six injected failures in one run

| | No doctor | Training Doctor |
|---|---|---|
| Step goodput | 15.1% | 96.9% |
| Time goodput | 6.4% | 66.8% |
| Final held-out accuracy | 25.0% | 94.6% |
| Final held-out loss | nan | 0.19 |
| Iterations used for 800 steps of progress | 800 | 826 |

## One fault at a time

| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) | What the doctor did |
|---|---|---|---|---|
| loss_spike | 19% -> 100% | 11% -> 83% | 33% -> 93% | skip_update |
| grad_explode | 19% -> 100% | 18% -> 83% | 25% -> 93% | skip_update |
| nan_grad | 19% -> 100% | 9% -> 75% | 25% -> 93% | skip_update |
| data_stall | 100% -> 100% | 55% -> 75% | 93% -> 94% | reuse_last_batch |
| lr_blowup | 19% -> 100% | 18% -> 86% | 27% -> 93% | restore_lr |
| weight_corrupt | 19% -> 100% | 19% -> 75% | 25% -> 94% | rollback |

## Cost of monitoring (clean run, no faults)

- Added time per step: **0.54 ms** (this toy model's step takes under 1 ms; on a real model the same absolute cost is a tiny fraction of a step).
- Accuracy with and without the doctor: 92.9% vs 92.9% (false interventions in the clean run: 0).

## What the doctor said during the headline run

- step 120: `loss_spike,grad_explosion` -> **skip_update**. outlier batch producing an exploding update (corrupt inputs or labels) -> skip this update so the weights are never touched
- step 224: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 250: `data_stall` -> **reuse_last_batch**. input pipeline stall: step time is dominated by waiting for data (slow storage or a hung loader worker) -> stop waiting on the slow source and reuse the last batch; probe again later
- step 336: `grad_explosion` -> **skip_update**. gradient explosion (learning rate too high or an unstable layer) -> skip this update; consider gradient clipping or a lower learning rate
- step 342: `loss_plateau` -> **advisory**. learning has stalled or converged -> stop early, or try a learning-rate decay (advisory only, no action taken)
- step 448: `nan_grad` -> **skip_update**. non-finite gradients from a finite loss: overflow/underflow in backward (e.g. log(0), division by zero, fp16 overflow) -> skip this update; consider gradient clipping or loss scaling
- step 560: `lr_drift` -> **restore_lr**. learning rate changed unexpectedly (scheduler bug or a bad override) -> restore the expected learning rate before the update is applied
- step 672: `param_blowup` -> **rollback**. weights are blowing up (training is diverging) -> roll back to the last good checkpoint and lower the learning rate [restored step 650, lr scale now 0.5]
