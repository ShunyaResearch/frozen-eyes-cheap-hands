"""Table 3 (language experiments on LIBERO-Goal) and the numbers in its section and appendix, from the result files. Laptop, no GPU.
python3 analysis/language.py [results_dir]   (default results/paper)
"""
import json
import sys
from pathlib import Path

import numpy as np

REP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results/paper"
load = lambda n: json.loads((REP / f"{n}.json").read_text())
rng = np.random.default_rng(0)

# 1. Is the instruction used? Base controllers, standard LIBERO-Goal, 50 official starting states per task
ctl = load("control")
goal = lambda r: 100 * np.mean([x["success"] for x in r["rows"] if x["suite"] == "libero_goal"])
with_i = [goal(r) for r in ctl if not r["cfg"].get("blind")]
without = [goal(r) for r in ctl if r["cfg"].get("blind")]
print(f"1. instruction used: with {np.mean(with_i):.1f} (3 seeds: {', '.join(f'{x:.1f}' for x in with_i)}) / without {np.mean(without):.1f} (1 seed)")

# 2. Qwen code / one-hot label / random vector, official states 0-19, 2 seeds (400 episodes per version)
b = load("exp_b")
print("2. Qwen / label / random:", " / ".join(f"{100 * np.mean([r['success'] for r in b['results'] if r['name'].split('_')[1] == c]):.2f}" for c in ("qwen", "onehot", "random")))
if "rows" in b:  # episodes paired across versions: same seed number, task and starting state
    ep = {}
    for name, rows in b["rows"].items():
        c, s = name.split("_")[1], name.split("_")[2]
        for x in rows: ep.setdefault(c, {})[(s, x["tid"], x["trial"])] = float(x["success"])
    keys = sorted(ep["qwen"]); ep = {c: np.array([v[k] for k in keys]) for c, v in ep.items()}
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    diff = lambda c: 100 * (ep["qwen"][idx] - ep[c][idx]).mean(1)
    how = "paired bootstrap over episodes"
else:  # the paper's file keeps per-task rates only: unpaired bootstrap over episodes rebuilt from them
    ep = {}
    for r in b["results"]:
        ep.setdefault(r["name"].split("_")[1], []).extend(np.repeat([1, 0], [round(20 * p), 20 - round(20 * p)]) for p in r["per_task"].values())
    ep = {k: np.concatenate(v) for k, v in ep.items()}
    boot = lambda v: v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    diff = lambda c: 100 * (boot(ep["qwen"]) - boot(ep[c]))
    how = "unpaired bootstrap over episodes (episode rows were not kept)"
for c in ("onehot", "random"):
    d = diff(c)
    print(f"   Qwen minus {c}: {100 * (ep['qwen'].mean() - ep[c].mean()):+.2f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]  ({how})")

# 3. New phrasings: 90 frozen sentences; indirect requests and end-state descriptions, 2 seeds x 3 starting states
f = load("exp_f_sim")
names = {"M1": "Qwen code inside C", "M2": "Qwen picks", "M3": "MiniLM picks", "M4": "word overlap"}
line = []
for m in ("M1", "M2", "M3", "M4"):
    v = [x for s in (0, 1) for (t, lv, _), r in zip(f["sentences"], f["success"][f"{m}_{s}"]) if lv in ("indirect", "goal") for x in r]
    line.append(f"{names[m]} {100 * np.mean(v):.1f}")
print("3. new phrasings (indirect + end state):", " / ".join(line))
keep = [i for i, (_, lv, _) in enumerate(f["sentences"]) if lv in ("indirect", "goal")]  # 60 sentences x 3 states x 2 seeds
per = {m: np.array([np.mean([x for s in (0, 1) for x in f["success"][f"{m}_{s}"][i]]) for i in keep]) for m in ("M1", "M2", "M3", "M4")}
bs = np.random.default_rng(0).integers(0, len(keep), (10000, len(keep)))  # resample sentences
q = lambda x: f"[{np.percentile(x, 2.5):.1f}, {np.percentile(x, 97.5):.1f}]"
print("   95% intervals over sentences:", " / ".join(f"{names[m]} {q(100 * per[m][bs].mean(1))}" for m in per),
      f"/ MiniLM picks minus Qwen picks {q(100 * (per['M3'] - per['M2'])[bs].mean(1))}")

# 4. Held-out compositions: tasks 2 and 4 held out one at a time, 2 seeds; held-out task 50 episodes, the 9 trained tasks 20 each
a = load("exp_a")
lang = json.loads((Path(__file__).resolve().parent.parent / "data/languages.json").read_text())
print("4. held-out compositions (success on the held-out task, %; on the 9 trained tasks, %):")
for c, nm in (("qwen", "Qwen code"), ("split", "grounded phrases"), ("split_id", "labels")):
    for h in (2, 4):
        rs = sorted([r for r in a["results"] if r["cond"] == c and r["held_out"] == h], key=lambda r: r["name"])
        print(f"   {nm:16s} held out '{lang[h]}': " + ", ".join(f"{100 * r['H']['success']:.0f}" for r in rs)
              + " | trained 9: " + ", ".join(f"{100 * r['trained9']['success']:.0f}" for r in rs))
