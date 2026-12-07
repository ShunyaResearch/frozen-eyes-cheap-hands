"""Tables 1 and 2, the per-axis figure's numbers and the appendix tables, from the locked-test result files. Runs on a laptop, no GPU.
python3 analysis/tables.py [results_dir]   (default results/paper) -> <results_dir>/tables.md, <results_dir>/summary.json

Statistics
- Cell = (suite, axis): 100 locked variants x 3 seeds. Rate = mean over all 300 episodes.
- Suite total = LIBERO-Plus Table 10 weighting: cells weighted by the full benchmark's variant counts (Table 7);
  checked to reproduce Table 10's totals (OpenVLA-OFT Goal 63.0, Long 66.4, LIBERO-Plus Goal 70.7, Long 77.7).
- 95% intervals: two-level bootstrap, 10,000 resamples: the 3 training seeds are resampled, then the 100 variants
  within each cell. Differences between controllers are paired (the same seed indices and variants for every controller).
  Rows from one seed only (the released-evaluator text) resample variants alone.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent
REP = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "results/paper"
AXES = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]
SHORT = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
SUITES = [("libero_goal", "Goal"), ("libero_10", "Long")]
COUNTS = {"Goal": [408, 409, 410, 279, 281, 379, 403], "Long": [419, 393, 383, 274, 289, 449, 385]}  # LIBERO-Plus Table 7
TABLE10 = {  # LIBERO-Plus (arXiv 2510.13626v3) Table 10, Goal and Long rows: 7 axes + Total
    "OpenVLA": {"Goal": [2.5, 2.7, 21.5, 9.0, 27.1, 19.5, 25.6, 15.1], "Long": [0.0, 3.0, 22.2, 10.6, 19.4, 17.6, 28.3, 14.3]},
    "OpenVLA-OFT": {"Goal": [62.0, 25.2, 53.2, 93.9, 92.5, 75.2, 59.1, 63.0], "Long": [38.7, 38.2, 87.0, 89.4, 86.8, 63.5, 76.9, 66.4]},
    "OpenVLA-OFT_w": {"Goal": [16.4, 39.9, 47.1, 85.3, 89.0, 54.9, 61.8, 53.3], "Long": [6.2, 43.8, 77.3, 46.0, 90.7, 43.0, 72.0, 52.2]},
    "OpenVLA-OFT_m": {"Goal": [56.6, 17.1, 47.6, 87.8, 94.7, 65.7, 46.6, 56.2], "Long": [41.0, 31.8, 88.3, 82.1, 85.5, 69.9, 61.0, 63.9]},
    "NORA": {"Goal": [2.9, 31.1, 56.6, 60.6, 60.5, 18.2, 53.9, 38.8], "Long": [1.2, 39.4, 64.0, 30.3, 54.0, 15.1, 59.5, 36.3]},
    "WorldVLA": {"Goal": [0.3, 30.6, 42.2, 68.8, 30.3, 13.5, 47.4, 31.8], "Long": [0.0, 12.2, 20.6, 20.4, 1.7, 1.6, 4.4, 8.2]},
    "UniVLA": {"Goal": [3.9, 37.9, 45.6, 89.6, 78.3, 33.5, 22.6, 40.7], "Long": [1.9, 53.2, 64.2, 65.7, 74.4, 25.4, 16.4, 39.9]},
    "pi0": {"Goal": [12.3, 5.6, 39.3, 84.2, 76.5, 76.5, 44.7, 44.9], "Long": [3.8, 3.6, 68.4, 74.5, 69.5, 64.4, 69.6, 48.4]},
    "pi0-FAST": {"Goal": [70.8, 20.5, 47.3, 95.3, 60.9, 69.7, 51.6, 57.5], "Long": [33.2, 12.0, 43.6, 91.6, 44.6, 46.1, 47.8, 43.4]},
    "RIPT-VLA": {"Goal": [65.7, 23.2, 45.4, 74.2, 79.7, 71.0, 59.8, 58.0], "Long": [34.1, 38.4, 88.3, 93.4, 89.3, 66.4, 79.2, 67.5]},
    "LIBERO-Plus (trained on perturbed data)": {"Goal": [93.9, 24.7, 55.1, 96.8, 94.0, 93.4, 53.9, 70.7], "Long": [82.6, 40.7, 94.8, 83.2, 85.1, 80.6, 80.3, 77.7]},
}
SEEDS = [0, 1, 2]
LADDER = [("base", "Base"), ("aug", "+ augmentation"), ("ra", "+ re-rendering"), ("rb", "+ paraphrases (final)")]
B = 10000
rng = np.random.default_rng(0)

V = json.loads((H / "data/final_subset.json").read_text())["variants"]
key = [(v["suite"], v["name"]) for v in V]
axis_of = {(v["suite"], v["name"]): v["axis"] for v in V}
cells = {(su, a): [i for i, k in enumerate(key) if k[0] == su and axis_of[k] == a] for su, _ in SUITES for a in AXES}
for c, ix in cells.items(): assert len(ix) == 100, (c, len(ix))
BOOT = {c: rng.integers(0, 100, size=(B, 100)) for c in cells}  # the same resamples for every controller -> paired
SBOOT = rng.integers(0, len(SEEDS), size=(B, len(SEEDS)))  # training seeds, resampled with replacement


def draws(m, ix, bv):
    """B bootstrap rates (%) of one cell; m is variants x seeds (seeds resampled too) or a per-variant vector."""
    x = m[ix][bv]
    if x.ndim == 2: return 100 * x.mean(axis=1)
    x = np.take_along_axis(x, np.broadcast_to(SBOOT[:, None, :], (len(bv), x.shape[1], SBOOT.shape[1])), axis=2)
    return 100 * np.nanmean(x, axis=(1, 2))


def load(tag):
    f = REP / f"{tag}.json"
    return json.loads(f.read_text())["rows"] if f.exists() else None


def matrix(prefix, seeds=SEEDS):
    """variants x seeds success matrix for one controller (NaN where missing)."""
    m = np.full((len(V), len(seeds)), np.nan); idx = {k: i for i, k in enumerate(key)}
    for j, s in enumerate(seeds):
        rows = load(f"final_plus_{prefix}{s}")
        if rows is None: continue
        for r in rows: m[idx[(r["suite"], r["tid"])], j] = r["success"]
    return m


def per_variant(m):
    return np.nanmean(m, axis=1) if not np.isnan(m).all() else None


def cell_rates(pv):
    return {c: 100 * pv[ix].mean() for c, ix in cells.items()}


def total(rates, su_name):
    su = dict((n, s) for s, n in SUITES)[su_name]; w = np.array(COUNTS[su_name], float)
    return float(sum(rates[(su, a)] * wi for a, wi in zip(AXES, w)) / w.sum())


def boot_totals(pv):
    """B bootstrap draws of each suite total and the both-suite total."""
    out = {}
    for su, nm in SUITES:
        w = np.array(COUNTS[nm], float); acc = np.zeros(B)
        for a, wi in zip(AXES, w): ix = np.array(cells[(su, a)]); acc += wi * draws(pv, ix, BOOT[(su, a)])
        out[nm] = acc / w.sum()
    wg, wl = sum(COUNTS["Goal"]), sum(COUNTS["Long"]); out["Both"] = (out["Goal"] * wg + out["Long"] * wl) / (wg + wl)
    return out


def boot_cells(pv):
    return {c: draws(pv, np.array(ix), BOOT[c]) for c, ix in cells.items()}


ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
fmt = lambda x, lo, hi: f"{x:.1f} [{lo:.1f}, {hi:.1f}]"
md, summary = [], {"bootstrap": B}

# ---------- main table + ladder ----------
pvs, mats = {}, {}
for p, nm in LADDER:
    m = matrix(p); pv = per_variant(m)
    if pv is not None and not np.isnan(pv).any(): pvs[p], mats[p] = pv, m
    elif pv is not None: print(f"WARNING {nm}: {int(np.isnan(pv).sum())} variants missing; skipped")
md.append("# Locked LIBERO-Plus test\n\n1,400 locked LIBERO-Plus variants (100 per suite and axis), 3 seeds each; totals weighted like LIBERO-Plus Table 10. 95% bootstrap intervals over training seeds and variants.\n")
for su, nm in SUITES:
    md.append(f"\n## {nm}\n\n| Controller | " + " | ".join(SHORT) + " | **Total** |\n|---|" + "---|" * 8)
    for p, lab in LADDER:
        if p not in pvs: continue
        r = cell_rates(pvs[p]); bt = boot_totals(mats[p])[nm]; t = total(r, nm)
        md.append(f"| {lab} | " + " | ".join(f"{r[(su, a)]:.0f}" for a in AXES) + f" | **{fmt(t, *ci(bt))}** |")
        summary.setdefault(p, {})[nm] = {"cells": [r[(su, a)] for a in AXES], "total": t, "ci": ci(bt)}
for p, lab in LADDER:
    if p in pvs: bt = boot_totals(mats[p])["Both"]; summary[p]["Both"] = {"total": float(np.mean(bt)), "ci": ci(bt)}

# per-seed totals (spread across training seeds)
md.append("\n## Per training seed (total, Table 10 weighting)\n\n| Controller | Goal s0 / s1 / s2 | Long s0 / s1 / s2 |\n|---|---|---|")
for p, lab in LADDER:
    if p not in mats: continue
    row = []
    for su, nm in SUITES:
        row.append(" / ".join(f"{total(cell_rates(mats[p][:, j]), nm):.1f}" if not np.isnan(mats[p][:, j]).any() else "-" for j in range(len(SEEDS))))
    md.append(f"| {lab} | {row[0]} | {row[1]} |")

# ladder steps (paired)
md.append("\n## What each step adds (paired differences in total, 95% CI)\n\n| Step | Goal | Long | Both |\n|---|---|---|---|")
steps = [(LADDER[i - 1], LADDER[i]) for i in range(1, len(LADDER))] + [(LADDER[0], LADDER[-1])]
for (pa, la), (pb, lb) in steps:
    if pa not in pvs or pb not in pvs: continue
    A, Bt = boot_totals(mats[pa]), boot_totals(mats[pb]); cols = []
    for nm in ("Goal", "Long", "Both"):
        d = Bt[nm] - A[nm]
        pt = (total(cell_rates(pvs[pb]), nm) - total(cell_rates(pvs[pa]), nm)) if nm != "Both" else float(np.mean(d))
        cols.append(fmt(pt, *ci(d))); summary.setdefault("steps", {})[f"{pa}->{pb}"] = summary.get("steps", {}).get(f"{pa}->{pb}", {}) | {nm: [pt, *ci(d)]}
    md.append(f"| {la} -> {lb} | " + " | ".join(cols) + " |")
# per-axis step: the final controller against + augmentation
if "rb" in pvs and "aug" in pvs:
    md.append("\n### Per axis: final minus + augmentation, paired 95% CI\n\n| Suite | " + " | ".join(SHORT) + " |\n|---|" + "---|" * 7)
    ca, cb = boot_cells(mats["aug"]), boot_cells(mats["rb"]); ra, rb_ = cell_rates(pvs["aug"]), cell_rates(pvs["rb"])
    for su, nm in SUITES: md.append(f"| {nm} | " + " | ".join(fmt(rb_[(su, a)] - ra[(su, a)], *ci(cb[(su, a)] - ca[(su, a)])) for a in AXES) + " |")

# ---------- B1 row ----------
b1 = [load(f"final_plus_b1_rb{s}") for s in SEEDS]
if "rb" in pvs and all(x is not None for x in b1):
    md.append("\n## + MiniLM picker: the instruction matched to one of the 20 known tasks\n\n| | Goal language | Long language | Goal total | Long total |\n|---|---|---|---|---|")
    mb1 = mats["rb"].copy(); idx = {k: i for i, k in enumerate(key)}
    for j, rows in enumerate(b1):
        acc = {}
        for r in rows: acc.setdefault(idx[(r["suite"], r["tid"])], []).append(r["success"])
        for i, xs in acc.items(): mb1[i, j] = np.mean(xs)
    pvb = per_variant(mb1); rf, rb1 = cell_rates(pvs["rb"]), cell_rates(pvb)
    for lab, r, pv in (("final (free wording)", rf, mats["rb"]), ("final + MiniLM picker", rb1, mb1)):
        bt = boot_totals(pv)
        md.append(f"| {lab} | {r[('libero_goal', AXES[2])]:.0f} | {r[('libero_10', AXES[2])]:.0f} | {fmt(total(r, 'Goal'), *ci(bt['Goal']))} | {fmt(total(r, 'Long'), *ci(bt['Long']))} |")
    summary["b1"] = {"lang_goal": rb1[("libero_goal", AXES[2])], "lang_long": rb1[("libero_10", AXES[2])], "total_goal": total(rb1, "Goal"), "total_long": total(rb1, "Long")}

# ---------- buggy-instruction row (seed 0) ----------
bug = load("final_plus_buggy_rb0")
if bug is not None and "rb" in mats and not np.isnan(mats["rb"][:, 0]).any():
    idx = {k: i for i, k in enumerate(key)}; m0 = mats["rb"][:, 0].copy(); mb = m0.copy(); seen = 0
    for r in bug: i = idx[(r["suite"], r["tid"])]; assert axis_of[key[i]] != AXES[2]; mb[i] = r["success"]; seen += 1
    assert seen == 1200, seen
    md.append("\n## Instruction text as LIBERO-Plus's released evaluator gives it (seed 0; intervals over variants only)\n\nNon-language variants get the scene file name as the instruction (original + perturbation settings); language variants are the same either way.\n\n| Instruction text | Goal total | Long total | Both |\n|---|---|---|---|")
    B0, Bb = boot_totals(m0), boot_totals(mb)
    for lab, pv, bt in (("clean (our main rows)", m0, B0), ("as released evaluator", mb, Bb)):
        r = cell_rates(pv); md.append(f"| {lab} | {fmt(total(r, 'Goal'), *ci(bt['Goal']))} | {fmt(total(r, 'Long'), *ci(bt['Long']))} | {fmt(float(np.mean(bt['Both'])), *ci(bt['Both']))} |")
    d = {nm: Bb[nm] - B0[nm] for nm in ("Goal", "Long", "Both")}
    md.append(f"| difference (paired) | {fmt(float(np.mean(d['Goal'])), *ci(d['Goal']))} | {fmt(float(np.mean(d['Long'])), *ci(d['Long']))} | {fmt(float(np.mean(d['Both'])), *ci(d['Both']))} |")
    rbug = cell_rates(mb); summary["buggy"] = {nm: {"cells": [rbug[(su, a)] for a in AXES], "total": total(rbug, nm)} for su, nm in SUITES}

# ---------- standard LIBERO, 50 trials per task ----------
std = [load(f"final_standard_rb{s}") for s in SEEDS]
ctl = json.loads((REP / "control.json").read_text()) if (REP / "control.json").exists() else []
base_std = {nm: np.mean([100 * np.mean([x["success"] for x in r["rows"] if x["suite"] == su]) for r in ctl if not r["cfg"].get("blind")]) if ctl else float("nan") for su, nm in SUITES}
if all(x is not None for x in std):
    md.append("\n## Standard LIBERO (50 trials per task, 3 seeds)\n\n| Suite | s0 / s1 / s2 | Mean ± sd | Base (3 seeds) |\n|---|---|---|---|")
    for su, nm in SUITES:
        ps = [100 * np.mean([r["success"] for r in rows if r["suite"] == su]) for rows in std]
        assert all(len([r for r in rows if r["suite"] == su]) == 500 for rows in std)
        md.append(f"| {nm} | " + " / ".join(f"{p:.1f}" for p in ps) + f" | {np.mean(ps):.1f} ± {np.std(ps, ddof=1):.1f} | {base_std[nm]:.1f} |")
        summary.setdefault("standard", {})[nm] = ps

# ---------- comparison with LIBERO-Plus Table 10 ----------
if "rb" in summary:
    for su, nm in SUITES:
        md.append(f"\n## Comparison: LIBERO-Plus Table 10, {nm}\n\n| Model | " + " | ".join(SHORT) + " | Total |\n|---|" + "---|" * 8)
        rows = [(m, v[nm]) for m, v in TABLE10.items()]
        rows.append(("**Ours (frozen V-JEPA 2 + Qwen3-8B, 5.8M trained), 3 seeds**", summary["rb"][nm]["cells"] + [summary["rb"][nm]["total"]]))
        if "buggy" in summary: rows.append(("Ours, released-evaluator instruction text (seed 0)", summary["buggy"][nm]["cells"] + [summary["buggy"][nm]["total"]]))
        for m, v in sorted(rows, key=lambda x: -x[1][-1]): md.append(f"| {m} | " + " | ".join(f"{x:.1f}" for x in v) + " |")

(REP / "tables.md").write_text("\n".join(md) + "\n"); (REP / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("\n".join(md))
