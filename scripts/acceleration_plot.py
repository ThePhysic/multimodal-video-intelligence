"""Render measured GPU and backend results using the published machine-readable data."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    report = Path("reports/acceleration")
    backends = json.loads((report/"backends.json").read_text())
    kernels = json.loads((report/"kernels.json").read_text())
    pipeline = json.loads((report/"decode-to-result.json").read_text())
    names = list(backends["quality"])
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    axis = axes[0]
    y = np.arange(len(names))
    for batch, marker, color, offset in [("1","o","#235e87",-0.11), ("16","s","#cd632e",0.11)]:
        m = [backends["benchmark"][batch][k]["clips_per_s"] for k in names]
        axis.scatter(m, y+offset, marker=marker, color=color, label=f"Batch {batch}")
    axis.set_yticks(y, [f"{n}\n{backends['quality'][n]['accuracy']:.1%} accuracy" for n in names])
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.set_xlabel("Clips per second · log scale")
    axis.set_title("Host tensor to host logits")
    axis.legend()
    axis = axes[1]
    for batch, color, offset in [("1","#235e87",-0.16), ("16","#cd632e",0.16)]:
        labels = ["eager","scalar","four"]
        axis.barh(np.arange(3)+offset, [kernels[batch][x]["kernel_us_per_call"] for x in labels],
                  height=0.29, color=color, label=f"Batch {batch}")
    axis.set_yticks(range(3), ["PyTorch eager","CUDA scalar","CUDA four-pixel"])
    axis.invert_yaxis()
    axis.set_xlabel("Sum of GPU kernel time (µs)")
    axis.set_title("Normalized RGB preprocessing")
    axis.legend()
    axis = axes[2]
    names = list(pipeline["request_ms"])
    for i, name in enumerate(names):
        m = pipeline["request_ms"][name]
        axis.plot([m["p50"],m["p95"]], [i,i], color="#557077", lw=3)
        axis.scatter(m["p50"],i, color="#235e87", marker="o",label="Median" if i == 0 else None)
        axis.scatter(m["p95"],i, color="#cd632e", marker="s",label="P95" if i == 0 else None)
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_xlabel("End-to-end request latency (ms)")
    axis.set_title("Seek-free replay from file start")
    axis.legend()
    for axis in axes:
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
    figure.savefig(report/"accuracy-throughput-latency.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
