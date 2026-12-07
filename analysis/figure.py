"""The per-axis figure (success per kind of change), from <results_dir>/summary.json (run tables.py first).
python3 analysis/figure.py [results_dir] -> <results_dir>/ladder.pdf, ladder.png"""
import json
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
REP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results/paper"; S = json.loads((REP / "summary.json").read_text())
AX = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
RUNGS = [("base", "Base"), ("aug", "+ image aug."), ("ra", "+ re-rendering"), ("rb", "+ paraphrases")]
COL = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]  # one hue, light -> dark: the ladder is ordered
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5, "font.family": "serif"})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
x = np.arange(8); w = 0.2
for ax, su in zip(axs, ("Goal", "Long")):
    for i, (k, lab) in enumerate(RUNGS):
        v = S[k][su]["cells"] + [S[k][su]["total"]]
        ax.bar(x + (i - 1.5) * w, v, w * 0.9, color=COL[i], label=lab, edgecolor="white", linewidth=0.4)
    lo, hi = S["rb"][su]["ci"]; ax.errorbar(7 + 1.5 * w, S["rb"][su]["total"], yerr=[[S["rb"][su]["total"] - lo], [hi - S["rb"][su]["total"]]], color="black", lw=0.8, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(AX + ["Total"], rotation=30, ha="right"); ax.set_title(f"LIBERO-{su}")
    ax.axvline(6.5, color="#999", lw=0.6, ls=":"); ax.set_ylim(0, 100); ax.grid(axis="y", color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Success (%)")
axs[1].legend(loc="upper center", bbox_to_anchor=(-0.05, -0.32), ncol=4, frameon=False)
fig.savefig(REP / "ladder.pdf", bbox_inches="tight"); fig.savefig(REP / "ladder.png", dpi=200, bbox_inches="tight")
print("ok")
