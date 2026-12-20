"""Plots and a markdown summary for the demo."""
import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .multiseed import fmt, fmt_ci, nan_note

BASE_C, DOC_C = "#c0504d", "#2e8b57"


def _curve(res, cap=1e2):
    xs = [t[1] for t in res.loss_trace]
    ys = [min(t[2], cap) if math.isfinite(t[2]) else float("nan") for t in res.loss_trace]
    return list(range(len(ys))), ys


def plot_headline(base, doc, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    labels = ["No doctor", "Training Doctor"]
    cols = [BASE_C, DOC_C]

    gp = [base.goodput["step_goodput"] * 100, doc.goodput["step_goodput"] * 100]
    ax[0].bar(labels, gp, color=cols)
    ax[0].set_ylim(0, 105); ax[0].set_title("Step goodput (%)\nshare of iterations that made real progress")
    for i, v in enumerate(gp):
        ax[0].text(i, v + 2, f"{v:.0f}%", ha="center", fontweight="bold")

    acc = [base.final_eval_acc * 100, doc.final_eval_acc * 100]
    ax[1].bar(labels, acc, color=cols)
    ax[1].set_ylim(0, 105); ax[1].set_title("Final held-out accuracy (%)")
    for i, v in enumerate(acc):
        ax[1].text(i, v + 2, f"{v:.0f}%", ha="center", fontweight="bold")

    for res, c, lab in ((base, BASE_C, "No doctor"), (doc, DOC_C, "Training Doctor")):
        x, y = _curve(res)
        ax[2].plot(x, y, color=c, lw=1.2, label=lab, alpha=0.9)
    ax[2].set_yscale("log"); ax[2].set_xlabel("iteration"); ax[2].set_ylabel("training loss (clipped at 100)")
    ax[2].set_title("Same run, same injected faults")
    seen = set()
    for ev in base.fault_log:
        idx = next((i for i, t in enumerate(base.loss_trace) if t[1] >= ev["step"]), None)
        if idx is not None:
            ax[2].axvline(idx, color="grey", ls=":", lw=1)
            ax[2].text(idx, ax[2].get_ylim()[1], ev["kind"], rotation=90, va="top", ha="right",
                       fontsize=7, color="grey")
    ax[2].legend(loc="center right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_scorecard(rows: List[Dict], path):
    names = [r["fault"] for r in rows]
    x = range(len(names)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, key, title in ((ax[0], "step_goodput", "Step goodput (%)"), (ax[1], "acc", "Final accuracy (%)")):
        a.bar([i - w / 2 for i in x], [r["base"][key] * 100 for r in rows], w, color=BASE_C, label="No doctor")
        a.bar([i + w / 2 for i in x], [r["doc"][key] * 100 for r in rows], w, color=DOC_C, label="Training Doctor")
        a.set_xticks(list(x)); a.set_xticklabels(names, rotation=20); a.set_ylim(0, 105); a.set_title(title)
    ax[0].legend()
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def write_markdown(path, clean, headline, rows, overhead_ms, doctor_events):
    b, d = headline
    L = ["# Training Doctor: results", ""]
    L += ["## Headline: six injected failures in one run", "",
          "| | No doctor | Training Doctor |", "|---|---|---|",
          f"| Step goodput | {b.goodput['step_goodput']*100:.1f}% | {d.goodput['step_goodput']*100:.1f}% |",
          f"| Time goodput | {b.goodput['time_goodput']*100:.1f}% | {d.goodput['time_goodput']*100:.1f}% |",
          f"| Final held-out accuracy | {b.final_eval_acc*100:.1f}% | {d.final_eval_acc*100:.1f}% |",
          f"| Final held-out loss | {b.final_eval_loss:.3g} | {d.final_eval_loss:.3g} |",
          f"| Iterations used for {b.total_steps} steps of progress | {b.goodput['iterations']} | {d.goodput['iterations']} |", ""]
    L += ["## One fault at a time", "",
          "| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) | What the doctor did |",
          "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['fault']} | {r['base']['step_goodput']*100:.0f}% -> {r['doc']['step_goodput']*100:.0f}% | "
                 f"{r['base']['time_goodput']*100:.0f}% -> {r['doc']['time_goodput']*100:.0f}% | "
                 f"{r['base']['acc']*100:.0f}% -> {r['doc']['acc']*100:.0f}% | {r['action']} |")
    L += ["", "## Cost of monitoring (clean run, no faults)", "",
          f"- Added time per step: **{overhead_ms:.2f} ms** (this toy model's step takes under 1 ms; "
          "on a real model the same absolute cost is a tiny fraction of a step).",
          f"- Accuracy with and without the doctor: {clean[1].final_eval_acc*100:.1f}% vs {clean[0].final_eval_acc*100:.1f}% "
          f"(false interventions in the clean run: {clean[1].doctor['counts']['skipped_updates'] + clean[1].doctor['counts']['rollbacks']}).",
          "", "## What the doctor said during the headline run", ""]
    for e in doctor_events:
        L.append(f"- step {e['step']}: `{','.join(e['kinds'])}` -> **{e['action']}**. {e['detail']}")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def _clean(o):
    """Make the payload valid JSON: NaN/Inf become null."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(payload), f, indent=2, default=str)


# ======================================================================================
# Multi-seed versions: bars are the mean over seeds, whiskers are the 95% CI of the mean.
# ======================================================================================
def _m(a, scale=100.0):
    return (a["mean"] or 0.0) * scale


def _s(a, scale=100.0):
    return (a["std"] or 0.0) * scale


def _e(a, scale=100.0):
    return (a["ci95"] or 0.0) * scale


def plot_headline_ms(agg, runs, path, n):
    """agg: {"baseline": {...}, "doctor": {...}} of aggregates; runs: [(baseline_run, doctor_run), ...]."""
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 2.4]})
    labels, cols = ["No doctor", "Training Doctor"], [BASE_C, DOC_C]
    panels = ((ax[0], "step_goodput", "Step goodput (%)"), (ax[1], "time_goodput", "Time goodput (%)"),
              (ax[2], "acc", "Final held-out accuracy (%)"))
    for a_, key, title in panels:
        vals = [agg["baseline"][key], agg["doctor"][key]]
        a_.bar(labels, [_m(v) for v in vals], yerr=[_e(v) for v in vals], capsize=6, color=cols)
        a_.set_ylim(0, 118); a_.set_title(f"{title}\nmean, 95% CI whiskers, n={n} seeds")
        for i, v in enumerate(vals):
            a_.text(i, _m(v) + _e(v) + 2, f"{_m(v):.1f} ± {_s(v):.1f}", ha="center", fontweight="bold", fontsize=9)
    for k, (base, doc) in enumerate(runs):
        for res, c in ((base, BASE_C), (doc, DOC_C)):
            x, y = _curve(res)
            ax[3].plot(x, y, color=c, lw=1.4 if k == 0 else 0.7, alpha=0.95 if k == 0 else 0.25,
                       label=("No doctor" if c == BASE_C else "Training Doctor") if k == 0 else None)
    ax[3].set_yscale("log"); ax[3].set_xlabel("iteration"); ax[3].set_ylabel("training loss (clipped at 100)")
    ax[3].set_title(f"Loss curves, all {n} seeds (first seed in bold)")
    for ev in runs[0][0].fault_log:
        idx = next((i for i, t in enumerate(runs[0][0].loss_trace) if t[1] >= ev["step"]), None)
        if idx is not None:
            ax[3].axvline(idx, color="grey", ls=":", lw=1)
            ax[3].text(idx, ax[3].get_ylim()[1], ev["kind"], rotation=90, va="top", ha="right", fontsize=7, color="grey")
    ax[3].legend(loc="center right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_scorecard_ms(rows: List[Dict], path, n):
    names = [r["fault"] for r in rows]
    x = list(range(len(names))); w = 0.38
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
    for a_, key, title in ((ax[0], "step_goodput", "Step goodput (%)"), (ax[1], "time_goodput", "Time goodput (%)"),
                           (ax[2], "acc", "Final accuracy (%)")):
        a_.bar([i - w / 2 for i in x], [_m(r["base"][key]) for r in rows], w, yerr=[_e(r["base"][key]) for r in rows],
               capsize=3, color=BASE_C, label="No doctor")
        a_.bar([i + w / 2 for i in x], [_m(r["doc"][key]) for r in rows], w, yerr=[_e(r["doc"][key]) for r in rows],
               capsize=3, color=DOC_C, label="Training Doctor")
        a_.set_xticks(x); a_.set_xticklabels(names, rotation=20); a_.set_ylim(0, 108)
        a_.set_title(f"{title}: mean, 95% CI, n={n} seeds")
    ax[0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def _pair(b, d, key, pct=True, digits=1):
    return f"{fmt(b[key], pct, digits)} -> {fmt(d[key], pct, digits)}"


ACC_GAP_FLAG = 0.05      # flag if faults cost > 5 accuracy points vs the SAME seed's fault-free run


def stability_flags(clean_doc, headline_doc, rows, n_seeds, gaps):
    """Cells where the doctor looks unstable or trigger-happy: the point of running many seeds.
    Accuracy is compared with the same seed's clean run, so dataset difficulty is not blamed on the doctor."""
    flags = []
    fi = clean_doc["false_interventions"]
    if fi["max"]:
        k = sum(1 for v in clean_doc["false_interventions_per_seed"] if v > 0)
        flags.append(f"Clean run: false interventions in {k}/{n_seeds} seeds (max {fi['max']:.0f} in one run). "
                     "Thresholds in config.py are too sensitive for at least one seed.")
    cells = [("headline (6 faults)", headline_doc)] + [(r["fault"], r["doc"]) for r in rows]
    for name, d in cells:
        if d["step_goodput"]["min"] is not None and d["step_goodput"]["min"] < 0.9:
            flags.append(f"{name}: step goodput dropped to {d['step_goodput']['min'] * 100:.1f}% in the worst seed "
                         f"(mean {d['step_goodput']['mean'] * 100:.1f}%).")
        worst = max(gaps[name])
        if worst > ACC_GAP_FLAG:
            flags.append(f"{name}: in the worst seed, accuracy ended {worst * 100:.1f} points below that seed's "
                         "fault-free run.")
    for r in rows:
        if "(" in r["action"]:
            flags.append(f"{r['fault']}: the doctor did not react the same way in every seed: {r['action']}.")
    return flags


def write_markdown_ms(path, seeds, steps, clean, headline, rows, overhead, events_seed0, flags, randomized=False):
    n = len(seeds)
    cb, cd = clean["baseline"], clean["doctor"]
    hb, hd, hc = headline["baseline"], headline["doctor"], headline["doctor_counts"]
    sched = ("Seeds change the dataset, the model initialisation, the batch order **and the fault schedule**: "
             "each seed draws its own fault steps, magnitudes (log-uniform, roughly 0.3x to 3x of the defaults) "
             "and stall length. " if randomized else
             "Seeds change the dataset, the model initialisation and the batch order; the injected faults fire "
             "at the same steps, with the same magnitudes, in every seed. ")
    L = ["# Training Doctor: results", "",
         f"All numbers are **mean ± standard deviation over {n} seeds** ({', '.join(map(str, seeds))}), "
         f"{steps} steps per run. {sched}95% confidence intervals are Student-t intervals of the mean. "
         "Step goodput and accuracy are nearly deterministic per seed (stall detection reads wall-clock time); "
         "time goodput and overhead depend on the machine.", ""]
    L += [f"## Headline: six injected failures in one run ({n} seeds)", "",
          "| | No doctor | Training Doctor | 95% CI (doctor) |", "|---|---|---|---|",
          f"| Step goodput | {fmt(hb['step_goodput'])} | {fmt(hd['step_goodput'])} | {fmt_ci(hd['step_goodput'])} |",
          f"| Time goodput | {fmt(hb['time_goodput'])} | {fmt(hd['time_goodput'])} | {fmt_ci(hd['time_goodput'])} |",
          f"| Final held-out accuracy | {fmt(hb['acc'])} | {fmt(hd['acc'])} | {fmt_ci(hd['acc'])} |",
          f"| Final held-out loss | {fmt(hb['loss'], False, 3)}{nan_note(hb['loss'])} | "
          f"{fmt(hd['loss'], False, 3)}{nan_note(hd['loss'])} | |",
          f"| Iterations used for {steps} steps of progress | {fmt(hb['iterations'], False, 1)} | "
          f"{fmt(hd['iterations'], False, 1)} | |", "",
          f"Worst seed with the doctor: step goodput {hd['step_goodput']['min'] * 100:.1f}%, "
          f"accuracy {hd['acc']['min'] * 100:.1f}%. Worst seed without: step goodput "
          f"{hb['step_goodput']['min'] * 100:.1f}%, accuracy {hb['acc']['min'] * 100:.1f}%.", "",
          f"Accuracy gap vs the same seed's fault-free run (doctor, positive = faults cost accuracy): "
          f"{fmt(headline['acc_gap'])}, worst seed {headline['acc_gap']['max'] * 100:.1f} points.", "",
          "Doctor interventions per headline run (mean ± std): "
          + ", ".join(f"{k.replace('_', ' ')} {fmt(hc[k], False, 1)}" for k in
                      ("skipped_updates", "rollbacks", "lr_fixes", "stall_mitigations")) + ".", ""]
    L += [f"## One fault at a time ({n} seeds)", "",
          "| Fault | Step goodput (none -> doctor) | Time goodput (none -> doctor) | Accuracy (none -> doctor) "
          "| Accuracy gap vs clean run | Interventions per run | What the doctor did |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['fault']} | {_pair(r['base'], r['doc'], 'step_goodput')} | "
                 f"{_pair(r['base'], r['doc'], 'time_goodput')} | {_pair(r['base'], r['doc'], 'acc')} | "
                 f"{fmt(r['acc_gap'])} | {fmt(r['doc']['interventions'], False, 1)} | {r['action']} |")
    L += ["", f"## Cost of monitoring and false positives (clean run, no faults, {n} seeds)", "",
          f"- Added time per step: **{fmt(overhead, False, 2)} ms** (this toy model's step takes under 1 ms; "
          "on a real model the same absolute cost is a tiny fraction of a step).",
          f"- Accuracy with and without the doctor: {fmt(cd['acc'])} vs {fmt(cb['acc'])} "
          f"(identical in {clean['identical_acc_seeds']}/{n} seeds).",
          f"- False interventions per clean run: {fmt(cd['false_interventions'], False, 2)}; "
          f"seeds with at least one: **{sum(1 for v in cd['false_interventions_per_seed'] if v > 0)}/{n}**.",
          f"- Step goodput on clean runs: {fmt(cd['step_goodput'])}.", ""]
    L += ["## Stability check", ""]
    L += [f"- {f}" for f in flags] if flags else [
        f"- No unstable cells: no false positives on clean runs, no seed fell below 90% step goodput, and "
        f"no seed lost more than {ACC_GAP_FLAG * 100:.0f} accuracy points to the faults, across {n} seeds."]
    L += ["", f"## What the doctor said during the headline run (seed {seeds[0]})", ""]
    for e in events_seed0:
        L.append(f"- step {e['step']}: `{','.join(e['kinds'])}` -> **{e['action']}**. {e['detail']}")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")