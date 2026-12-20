"""python -m traindoctor.demo [--seeds 8]  ->  multi-seed benchmark, writes ./results/

Every scenario (clean, six faults in one run, each fault alone) is run with and without the
doctor for N seeds. Results are reported as mean ± std (plus a 95% CI) across seeds.
"""
import argparse
import dataclasses
import os
import random
import statistics
import time

from .faults import Fault, random_combined, random_single
from .multiseed import (action_label, aggregate, aggregate_records, fmt, record)
from .report import (plot_headline_ms, plot_scorecard_ms, stability_flags, write_json,
                     write_markdown_ms)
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


def schedules(steps, seed, randomize):
    """(combined fault list, {one-fault name: [Fault]}) for this seed."""
    if not randomize:
        return combined(steps), {n: [f] for n, f in ONE_FAULT.items()}
    rng = random.Random(seed * 7919 + 12345)        # independent of torch's seed
    return (random_combined(steps, rng),
            {n: [random_single(f.kind, steps, rng)] for n, f in ONE_FAULT.items()})


def _acted(run):
    """Distinct non-advisory actions the doctor took in a run."""
    return sorted({e["action"] for e in run.doctor["events"] if e["action"] != "advisory"})


def run_seed(seed, steps, overhead_reps, randomize=False):
    """Everything for one seed. Returns plain records plus the headline RunResults (for plots)."""
    out = {"seed": seed}

    # -- clean run: false positives + monitoring overhead (timing is paired and uses the median)
    per_step = {False: [], True: []}
    first = {}
    for rep in range(overhead_reps):
        for use_doc in (False, True):
            r = run_scenario("clean", steps, use_doctor=use_doc, seed=seed)
            g = r.goodput
            per_step[use_doc].append((g["time_total"] - g["time_data_wait"]) / g["iterations"] * 1000)
            first.setdefault(use_doc, r)
    out["overhead_ms"] = statistics.median(per_step[True]) - statistics.median(per_step[False])
    out["clean"] = {"baseline": record(first[False]), "doctor": record(first[True])}
    out["clean"]["identical_acc"] = abs(first[False].final_eval_acc - first[True].final_eval_acc) < 1e-6

    # -- headline: six failures in one run
    faults, singles = schedules(steps, seed, randomize)
    out["schedule"] = {"headline": [dataclasses.asdict(f) for f in faults],
                       "one_fault": {n: [dataclasses.asdict(f) for f in fs] for n, fs in singles.items()}}
    hb = run_scenario("headline-baseline", steps, faults, False, seed=seed)
    hd = run_scenario("headline-doctor", steps, faults, True, seed=seed)
    out["headline"] = {"baseline": record(hb), "doctor": record(hd), "events": hd.doctor["events"]}

    # -- one fault at a time
    out["one_fault"] = {}
    for name, fs in singles.items():
        b = run_scenario(name, steps, fs, False, seed=seed)
        d = run_scenario(name, steps, fs, True, seed=seed)
        out["one_fault"][name] = {"base": record(b), "doc": record(d), "actions": _acted(d)}
    return out, (hb, hd)


def build_aggregates(per_seed, seeds):
    n = len(seeds)
    clean_b = aggregate_records([p["clean"]["baseline"] for p in per_seed])
    clean_d = aggregate_records([p["clean"]["doctor"] for p in per_seed])
    # a "false intervention" on a clean run = anything the doctor did to a healthy run
    fi = [p["clean"]["doctor"]["interventions"] for p in per_seed]
    clean_d["false_interventions"] = aggregate(fi)
    clean_d["false_interventions_per_seed"] = fi
    clean = {"baseline": clean_b, "doctor": clean_d,
             "identical_acc_seeds": sum(1 for p in per_seed if p["clean"]["identical_acc"])}

    # accuracy gap = (this seed's fault-free doctor accuracy) - (doctor accuracy under faults).
    # Positive = the faults cost accuracy even with the doctor. Pairing by seed removes dataset difficulty.
    clean_acc = [p["clean"]["doctor"]["acc"] for p in per_seed]
    gaps = {"headline (6 faults)": [c - p["headline"]["doctor"]["acc"] for c, p in zip(clean_acc, per_seed)]}
    for name in ONE_FAULT:
        gaps[name.split(" (")[0]] = [c - p["one_fault"][name]["doc"]["acc"] for c, p in zip(clean_acc, per_seed)]

    hb = aggregate_records([p["headline"]["baseline"] for p in per_seed])
    hd = aggregate_records([p["headline"]["doctor"] for p in per_seed])
    headline = {"baseline": hb, "doctor": hd, "doctor_counts": hd,
                "acc_gap": aggregate(gaps["headline (6 faults)"])}

    rows = []
    for name in ONE_FAULT:
        cells = [p["one_fault"][name] for p in per_seed]
        rows.append({"fault": name.split(" (")[0],
                     "base": aggregate_records([c["base"] for c in cells]),
                     "doc": aggregate_records([c["doc"] for c in cells]),
                     "acc_gap": aggregate(gaps[name.split(" (")[0]]),
                     "action": action_label([c["actions"] for c in cells])})
    overhead = aggregate([p["overhead_ms"] for p in per_seed])
    return clean, headline, rows, overhead, gaps


def main():
    ap = argparse.ArgumentParser(description="Training Doctor multi-seed benchmark")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", type=int, default=8, help="number of seeds (5-10 recommended)")
    ap.add_argument("--seed", type=int, default=0, help="first seed; seeds are seed .. seed+seeds-1")
    ap.add_argument("--overhead-reps", type=int, default=2, help="timing repetitions per seed for the overhead estimate")
    ap.add_argument("--randomize-faults", action="store_true",
                    help="each seed draws its own fault steps, magnitudes and stall length (default: fixed schedule)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.seeds < 2:
        ap.error("--seeds must be at least 2 to compute a standard deviation")
    seeds = list(range(a.seed, a.seed + a.seeds))
    os.makedirs(a.out, exist_ok=True)

    print("warming up ..."); run_scenario("warmup", 150); run_scenario("warmup", 150, use_doctor=True)

    per_seed, runs, t_start = [], [], time.time()
    for i, seed in enumerate(seeds, 1):
        t0 = time.time()
        rec, pair = run_seed(seed, a.steps, a.overhead_reps, a.randomize_faults)
        per_seed.append(rec); runs.append(pair)
        h = rec["headline"]
        print(f"[{i}/{len(seeds)}] seed {seed}: headline step goodput "
              f"{h['baseline']['step_goodput'] * 100:5.1f}% -> {h['doctor']['step_goodput'] * 100:5.1f}%, "
              f"acc {h['baseline']['acc'] * 100:5.1f}% -> {h['doctor']['acc'] * 100:5.1f}%, "
              f"clean false interventions {rec['clean']['doctor']['interventions']}  "
              f"({time.time() - t0:.0f}s)")

    clean, headline, rows, overhead, gaps = build_aggregates(per_seed, seeds)
    hb, hd = headline["baseline"], headline["doctor"]
    flags = stability_flags(clean["doctor"], hd, rows, len(seeds), gaps)
    events0 = per_seed[0]["headline"]["events"]

    n = len(seeds)
    print(f"\n=== HEADLINE (6 faults in one run, mean ± std over {n} seeds) ===")
    print(f"{'':24s}{'no doctor':>20s}{'doctor':>20s}")
    for label, key in (("step goodput", "step_goodput"), ("time goodput", "time_goodput"), ("final accuracy", "acc")):
        print(f"{label:24s}{fmt(hb[key]):>20s}{fmt(hd[key]):>20s}")
    print(f"{'accuracy gap vs clean':24s}{'':>20s}{fmt(headline['acc_gap']):>20s}   (fault schedule: "
          f"{'randomized per seed' if a.randomize_faults else 'fixed'})")
    print(f"\n=== ONE FAULT AT A TIME (no doctor -> doctor, {n} seeds) ===")
    for r in rows:
        print(f"{r['fault']:14s} step goodput {fmt(r['base']['step_goodput'])} -> {fmt(r['doc']['step_goodput'])}"
              f"   accuracy {fmt(r['base']['acc'])} -> {fmt(r['doc']['acc'])}   [{r['action']}]")
    print(f"\n=== CLEAN RUN ===\noverhead {fmt(overhead, False, 2)} ms/step; false interventions per run "
          f"{fmt(clean['doctor']['false_interventions'], False, 2)}; accuracy identical in "
          f"{clean['identical_acc_seeds']}/{n} seeds")
    print("\n=== STABILITY ===")
    print("\n".join(f"- {f}" for f in flags) if flags else "no unstable cells")

    plot_headline_ms({"baseline": hb, "doctor": hd}, runs, os.path.join(a.out, "headline.png"), n)
    plot_scorecard_ms(rows, os.path.join(a.out, "scorecard.png"), n)
    write_markdown_ms(os.path.join(a.out, "summary.md"), seeds, a.steps, clean, headline, rows,
                      overhead, events0, flags, a.randomize_faults)
    write_json(os.path.join(a.out, "results.json"), {
        "steps": a.steps, "seeds": seeds, "n_seeds": n, "randomize_faults": a.randomize_faults,
        "stat_notes": "std = sample std (n-1); ci95 = half-width of a 95% Student-t interval of the mean; "
                      "non-finite values are excluded from mean/std and counted in n_nan",
        "overhead_ms_per_step": overhead,
        "clean": clean,
        "headline": {"baseline": hb, "doctor": hd, "acc_gap_vs_clean": headline["acc_gap"],
                     "doctor_events_seed0": events0},
        "one_fault": rows,
        "per_seed": per_seed,
    })
    print(f"\nSaved plots + summary.md + results.json to {a.out}{os.sep}  ({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()