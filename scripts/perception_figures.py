"""Regenerate figures from the committed frozen predictions and repeated timings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1] / "reports/perception"
study = json.loads((root / "study.json").read_text())
timing = json.loads((root / "training-efficiency.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
names = ["baseline", "random", "targeted"]
colors = ["#b1bec1", "#6994a4", "#187550"]
x = np.arange(2)
for i, (name, color) in enumerate(zip(names, colors)):
    v = study["models"][name]
    bars = axes[0].bar(
        x + 0.23 * (i - 1),
        [100 * v["accuracy"], 100 * v["failure_class_recall"]],
        0.22,
        label=name.capitalize(),
        color=color,
    )
    axes[0].bar_label(bars, fmt="%.1f", fontsize=8)
focus = study["failure"]["true_class"]
label = {"handwaving": "Hand-waving", "handclapping": "Hand-clapping"}.get(focus, focus.capitalize())
axes[0].set(
    xticks=x,
    xticklabels=["All actions", f"{label} recall"],
    ylim=(0, 106),
    ylabel="Held-out score (%)",
    title=f"{study['protocol']['budget_clips']} additional labels per update",
)
axes[0].legend(loc="lower left", frameon=False, fontsize=8)
for i, cache in enumerate((False, True)):
    vals = [
        r["including_setup_samples_per_second"]
        for r in timing["runs"]
        if r["host_array_cache"] == cache
    ]
    axes[1].plot([i - 0.13, i + 0.13], [np.median(vals)] * 2, color="#213c34", lw=2)
    axes[1].scatter(
        i + np.linspace(-0.08, 0.08, len(vals)),
        vals,
        color=colors[i + 1],
        s=42,
        zorder=3,
    )
axes[1].set(
    xlim=(-0.45, 1.45),
    xticks=[0, 1],
    xticklabels=["On-demand", "Host cache"],
    ylabel="Training samples/s, including setup",
    title=f"{len({r['repeat'] for r in timing['runs']})} matched training runs",
)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=0.2)
fig.savefig(root / "study.png", dpi=160)
