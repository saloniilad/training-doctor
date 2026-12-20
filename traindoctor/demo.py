"""python -m traindoctor.demo  ->  runs the full benchmark and writes ./results/"""
import argparse
import os
import statistics

from .faults import Fault
from .report import plot_headline, plot_scorecard, write_json, write_markdown
from .runner import run_scenario

ONE_FAULT = {
    "loss_spike (corrupt batch)": Fault("loss_spike", 150),
    "grad_explode": Fault("grad_explode", 150),
    "nan_grad": Fault("nan_grad", 150),
    "data_stall (40 slow fetches)": Fault("data_stall", 150, duration=40),
    "lr_blowup (scheduler bug)": Fault("lr_blowup", 150),
    "weight_corrupt (silent)": Fault("weight_corrupt", 150),
}


def combined(steps):
    s = lambda frac: int(steps * frac)
    return [Fault("loss_spike", s(0.15)), Fault("data_stall", s(0.28), duration=40),
            Fault("grad_explode", s(0.42)), Fault("nan_grad", s(0.56)), Fault("lr_blowup", s(0.70)),
            Fault("weight_corrupt", s(0.84))]


def summarize(r):
    g = r.goodput
    return {"step_goodput": g["step_goodput"], "time_goodput": g["time_goodput"],
            "acc": r.final_eval_acc, "loss": r.final_eval_loss}


def main():
    ap = argparse.ArgumentParser(description="Training Doctor benchmark")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("warming up ..."); run_scenario("warmup", 150); run_scenario("warmup", 150, use_doctor=True)

    print("1/3 clean run (cost of monitoring) ...")
    per_step = {False: [], True: []}
    for _rep in range(3):
        for d in (False, True):
            r = run_scenario("clean", a.steps, use_doctor=d, seed=a.seed)
            per_step[d].append((r.goodput["time_total"] - r.goodput["time_data_wait"]) / r.goodput["iterations"] * 1000)
    clean = (run_scenario("clean", a.steps, seed=a.seed), run_scenario("clean", a.steps, use_doctor=True, seed=a.seed))
    overhead_ms = statistics.median(per_step[True]) - statistics.median(per_step[False])
    print(f"    monitoring overhead: {overhead_ms:.2f} ms/step; clean accuracy "
          f"{clean[0].final_eval_acc:.3f} vs {clean[1].final_eval_acc:.3f}")

    print("2/3 headline: six failures in one run ...")
    faults = combined(a.steps)
    hb = run_scenario("headline-baseline", a.steps, faults, False, seed=a.seed)
    hd = run_scenario("headline-doctor", a.steps, faults, True, seed=a.seed)

    print("3/3 one fault at a time ...")
    rows = []
    for name, f in ONE_FAULT.items():
        b = run_scenario(name, a.steps, [f], False, seed=a.seed)
        d = run_scenario(name, a.steps, [f], True, seed=a.seed)
        acts = sorted({e["action"] for e in d.doctor["events"] if e["action"] != "advisory"})
        rows.append({"fault": name.split(" (")[0], "base": summarize(b), "doc": summarize(d),
                     "action": ", ".join(acts) or "nothing"})

    def pct(x): return f"{x * 100:5.1f}%"
    print("\n=== HEADLINE (6 faults in one run) ===")
    print(f"{'':24s}{'no doctor':>12s}{'doctor':>12s}")
    print(f"{'step goodput':24s}{pct(hb.goodput['step_goodput']):>12s}{pct(hd.goodput['step_goodput']):>12s}")
    print(f"{'time goodput':24s}{pct(hb.goodput['time_goodput']):>12s}{pct(hd.goodput['time_goodput']):>12s}")
    print(f"{'final accuracy':24s}{pct(hb.final_eval_acc):>12s}{pct(hd.final_eval_acc):>12s}")
    print("\n=== ONE FAULT AT A TIME (no doctor -> doctor) ===")
    for r in rows:
        print(f"{r['fault']:14s} step goodput {r['base']['step_goodput']*100:5.1f}% -> {r['doc']['step_goodput']*100:5.1f}%"
              f"   time goodput {r['base']['time_goodput']*100:5.1f}% -> {r['doc']['time_goodput']*100:5.1f}%"
              f"   accuracy {r['base']['acc']*100:5.1f}% -> {r['doc']['acc']*100:5.1f}%   [{r['action']}]")
    print("\n=== WHAT THE DOCTOR SAID ===")
    for e in hd.doctor["events"]:
        print(f"step {e['step']:4d}  {','.join(e['kinds']):24s} -> {e['action']:15s} {e['detail']}")

    plot_headline(hb, hd, os.path.join(a.out, "headline.png"))
    plot_scorecard(rows, os.path.join(a.out, "scorecard.png"))
    write_markdown(os.path.join(a.out, "summary.md"), clean, (hb, hd), rows, overhead_ms,
                   [e for e in hd.doctor["events"]])
    write_json(os.path.join(a.out, "results.json"),
               {"steps": a.steps, "seed": a.seed, "overhead_ms_per_step": overhead_ms,
                "headline": {"baseline": summarize(hb), "doctor": summarize(hd),
                             "doctor_counts": hd.doctor["counts"], "doctor_events": hd.doctor["events"]},
                "one_fault": rows})
    print(f"\nSaved plots + summary.md + results.json to {a.out}{os.sep}")


if __name__ == "__main__":
    main()
