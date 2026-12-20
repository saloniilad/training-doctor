"""Plots and a markdown summary for the demo."""
import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
