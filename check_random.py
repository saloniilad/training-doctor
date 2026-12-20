import json

d = json.load(open("results_random/results.json"))
for name in ("loss_spike (corrupt batch)", "weight_corrupt (silent)"):
    print("==", name)
    for p in d["per_seed"]:
        f = p["schedule"]["one_fault"][name][0]
        r = p["one_fault"][name]
        print(f"seed {p['seed']}: step {f['step']:3d} (step%50={f['step'] % 50:2d}) x{f['magnitude']:7.0f} | "
              f"no doctor: goodput {r['base']['step_goodput']*100:5.1f}% acc {r['base']['acc']*100:5.1f}% | "
              f"doctor: {r['actions']} goodput {r['doc']['step_goodput']*100:5.1f}% acc {r['doc']['acc']*100:5.1f}%")