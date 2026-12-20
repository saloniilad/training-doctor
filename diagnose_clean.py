from traindoctor import detectors
from traindoctor.detectors import Kind
from traindoctor.runner import run_scenario

orig = detectors.Detectors.check

def patched(self, s, expected_lr):
    out = orig(self, s, expected_lr)
    for f in out:
        if f.kind is Kind.LOSS_SPIKE:
            print(f"  step {s.step}: loss={s.loss:.4f} median={self.loss.median():.4f} "
                  f"sigma={self.loss.sigma():.4f} z={self.loss.zscore(s.loss):.1f} "
                  f"ratio={s.loss / self.loss.median():.2f} grad_norm={s.grad_norm:.3f} "
                  f"grad_median={self.grad.median():.3f}")
    return out

detectors.Detectors.check = patched

for s in (4, 5):
    print(f"--- seed {s}")
    run_scenario("clean", 800, use_doctor=True, seed=s)