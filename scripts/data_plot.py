"""Rebuild the corpus throughput plot from the recorded, matched benchmark."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    report = args.root / "reports"
    runs = json.loads((report / "corpus-benchmark.json").read_text())["runs"]
    serial = [r["video_hours_per_wall_hour"] for r in runs if r["mode"] == "serial"]
    parallel = [r["video_hours_per_wall_hour"] for r in runs if r["mode"] == "daft"]
    if len(serial) != len(parallel) or not serial:
        raise ValueError("The figure requires matched serial and parallel measurements")
    plt.rcParams["svg.hashsalt"] = "p3-kth-throughput"
    fig, ax = plt.subplots(figsize=(5.8, 3.5), layout="constrained")
    for count, (a, b) in enumerate(zip(serial, parallel), 1):
        ax.plot([0, 1], [a, b], marker="o", lw=1.8, label=f"Repeat {count}")
    ax.set(
        xticks=[0, 1],
        xticklabels=["Serial PyAV", "Daft · 4 workers"],
        xlim=(-0.24, 1.24),
        ylim=(0, max(serial + parallel) * 1.15),
        ylabel="Source video hours per wall-clock hour",
        title="Full-corpus rebuild throughput",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(report / "corpus-throughput.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
