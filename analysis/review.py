"""Experiments run after the locked test: tables from <results_dir>/review_plus_*.json. Laptop, no GPU.
python3 analysis/review.py [results_dir]   (default results/paper) -> <results_dir>/review_tables.md

label:   the final recipe with a one-hot label instead of the Qwen code; language variants get the label of the MiniLM pick.
         Compared with the final agent (free Qwen code) and with the final agent + MiniLM picker, paired over the same variants.
nonoise: Base without feature noise, robot-start variants only. Compared with Base, paired.
Statistics as tables.py: rate over 100 variants x 3 seeds per cell; totals with LIBERO-Plus Table 10 weights;
95% intervals from 10,000 two-level bootstrap resamples (the 3 training seeds, then variants within each cell), the same resamples for every agent.
"""
import json
import warnings
from pathlib import Path

import numpy as np

import sys
H = Path(__file__).resolve().parent.parent; REP = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "results/paper"
AXES = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]
SHORT = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
SUITES = [("libero_goal", "Goal"), ("libero_10", "Long")]
COUNTS = {"Goal": [408, 409, 410, 279, 281, 379, 403], "Long": [419, 393, 383, 274, 289, 449, 385]}
SEEDS, B = [0, 1, 2], 10000
rng = np.random.default_rng(0)
warnings.filterwarnings("ignore", "Mean of empty slice")
V = json.loads((H / "data/final_subset.json").read_text())["variants"]
key = [(v["suite"], v["name"]) for v in V]; idx = {k: i for i, k in enumerate(key)}; axis = {k: v["axis"] for k, v in zip(key, V)}
cells = {(su, a): np.array([i for i, k in enumerate(key) if k[0] == su and axis[k] == a]) for su, _ in SUITES for a in AXES}
BOOT = {c: rng.integers(0, 100, size=(B, 100)) for c in cells}
SB = rng.integers(0, 3, size=(B, 3))


def pv(tag_of_seed):
    """variants x seeds success matrix (NaN where a variant was not run)."""
    m = np.full((len(V), len(SEEDS)), np.nan)
    for j, s in enumerate(SEEDS):
        f = REP / f"{tag_of_seed(s)}.json"
        if not f.exists(): return None
        for r in json.loads(f.read_text())["rows"]: m[idx[(r["suite"], r["tid"])], j] = r["success"]
    return m


def cell(p, c): return 100 * np.nanmean(p[cells[c]])
def bcell(p, c):
    x = p[cells[c]][BOOT[c]]
    return 100 * np.nanmean(np.take_along_axis(x, np.broadcast_to(SB[:, None, :], x.shape), axis=2), axis=(1, 2))
def total(p, nm, boot=False):
    su = dict((n, s) for s, n in SUITES)[nm]; w = np.array(COUNTS[nm], float)
    f = bcell if boot else cell
    return sum(f(p, (su, a)) * wi for a, wi in zip(AXES, w)) / w.sum()


ci = lambda x: f"[{np.percentile(x, 2.5):.1f}, {np.percentile(x, 97.5):.1f}]"
md = ["# Review experiments (after the locked test)\n"]

# ---------- label ----------
lab, rb = pv(lambda s: f"review_plus_label{s}"), pv(lambda s: f"final_plus_rb{s}")
if lab is not None and not np.isnan(lab).any():
    b1 = rb.copy()  # final + MiniLM picker: language variants from the B1 runs
    for s in SEEDS:
        acc = {}
        for r in json.loads((REP / f"final_plus_b1_rb{s}.json").read_text())["rows"]: acc.setdefault(idx[(r["suite"], r["tid"])], []).append(r["success"])
        for i, xs in acc.items(): b1[i, s] = np.mean(xs)
    rows = [("Final agent (Qwen code, free wording)", rb), ("Final agent + MiniLM picker", b1), ("One-hot label + MiniLM picker", lab)]
    md.append("## One-hot label instead of the Qwen code (final recipe, 3 seeds)\n")
    for su, nm in SUITES:
        md.append(f"\n### {nm}\n\n| Agent | " + " | ".join(SHORT) + " | Total |\n|---|" + "---|" * 8)
        for lb, p in rows:
            md.append(f"| {lb} | " + " | ".join(f"{cell(p, (su, a)):.0f}" for a in AXES) + f" | {total(p, nm):.1f} {ci(total(p, nm, True))} |")
    vo = lambda p, su: sum(100 * np.nanmean(p[cells[(su, a)]], 1)[BOOT[(su, a)]].mean(1) * w for a, w in zip(AXES, COUNTS["Long"])) / sum(COUNTS["Long"])
    md.append("\nVariants resampled alone (seeds kept together), Long: label minus final " + ci(vo(lab, "libero_10") - vo(rb, "libero_10"))
              + ", label minus final + picker " + ci(vo(lab, "libero_10") - vo(b1, "libero_10")))
    md.append("\n### Paired differences (points, 95% CI)\n\n| | Goal total | Long total | Goal language | Long language |\n|---|---|---|---|---|")
    for lb, p in rows[:2]:
        d = [total(lab, nm) - total(p, nm) for _, nm in SUITES]; db = [total(lab, nm, True) - total(p, nm, True) for _, nm in SUITES]
        dl = [cell(lab, (su, AXES[2])) - cell(p, (su, AXES[2])) for su, _ in SUITES]; dlb = [bcell(lab, (su, AXES[2])) - bcell(p, (su, AXES[2])) for su, _ in SUITES]
        md.append(f"| label minus {lb.lower()} | {d[0]:+.1f} {ci(db[0])} | {d[1]:+.1f} {ci(db[1])} | {dl[0]:+.1f} {ci(dlb[0])} | {dl[1]:+.1f} {ci(dlb[1])} |")

# ---------- nonoise ----------
nn_ = pv(lambda s: f"review_plus_nonoise{s}"); base = pv(lambda s: f"final_plus_base{s}")
if nn_ is not None:
    md.append("\n## Base without feature noise, robot-start variants (3 seeds)\n\n| | Goal robot start | Long robot start |\n|---|---|---|")
    for lb, p in (("Base (feature noise up to 1.0)", base), ("Base without feature noise", nn_)):
        md.append(f"| {lb} | " + " | ".join(f"{cell(p, (su, AXES[1])):.1f} {ci(bcell(p, (su, AXES[1])))}" for su, _ in SUITES) + " |")
    md.append("| difference (paired) | " + " | ".join(f"{cell(nn_, (su, AXES[1])) - cell(base, (su, AXES[1])):+.1f} {ci(bcell(nn_, (su, AXES[1])) - bcell(base, (su, AXES[1])))}" for su, _ in SUITES) + " |")
    for s in SEEDS:
        r = json.loads((REP / f"review_plus_nonoise{s}.json").read_text())["rows"]
        md.append(f"\nseed {s}: " + ", ".join(f"{nm} {100 * np.mean([x['success'] for x in r if x['suite'] == su]):.0f}" for su, nm in SUITES))

(REP / "review_tables.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
