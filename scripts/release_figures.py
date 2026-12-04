"""Render presentation figures from the committed measurements. Run with the figures extra."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/demo/assets"
INK = "#182e39"
MUTED = "#4b6370"
TEAL = "#087e73"
BLUE = "#376887"
CLAY = "#a4512a"
GRID = "#d9e5e8"
BACKENDS = {
    "torch-fp32": "PyTorch CUDA",
    "ort-cpu": "ORT CPU",
    "ort-cuda": "ORT CUDA",
    "trt-fp32": "TensorRT FP32",
    "trt-fp16": "TensorRT FP16",
}


def read(name):
    return json.loads((ROOT / "reports" / name).read_bytes())


def canvas(title, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    fig.subplots_adjust(
        left=0.195, right=0.94, bottom=0.155, top=0.775, wspace=0.62, hspace=0.66
    )
    fig.text(0.045, 0.945, title, size=26, weight="bold", color=INK)
    fig.text(0.046, 0.887, subtitle, size=11, color=MUTED)
    return fig, axes.flat


def style(ax, title, unit, *, horizontal=True):
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=GRID, linewidth=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel(unit) if horizontal else ax.set_ylabel(unit)


def bars(ax, labels, values, colors, fmt):
    col = ax.barh(labels, values, color=colors, height=0.55)
    ax.invert_yaxis()
    ax.bar_label(col, labels=[fmt.format(v) for v in values], padding=5)
    ax.set_xlim(0, max(values) * 1.25)


def inference():
    report = read("acceleration/backends.json")
    kernels = read("acceleration/kernels.json")
    decode = read("acceleration/decode-to-result.json")
    fig, axes = canvas(
        "Inference at three measurement boundaries",
        "Targeted KTH classifier · NVIDIA RTX 4060 Laptop GPU and workstation CPU",
    )
    throughput, latency, kernel, replay = axes
    labels = list(BACKENDS.values())
    colors = [BLUE, BLUE, BLUE, BLUE, TEAL]
    bars(
        throughput,
        labels,
        [report["benchmark"]["16"][k]["clips_per_s"] for k in BACKENDS],
        colors,
        "{:,.0f}",
    )
    throughput.set_xticks([0, 4000, 8000, 12000], ["0", "4k", "8k", "12k"])
    style(throughput, "Throughput · batch 16", "Clips/s · host tensor to host logits")
    bars(
        latency,
        labels,
        [report["benchmark"]["1"][k]["request_ms"]["p50"] for k in BACKENDS],
        [BLUE, TEAL, BLUE, BLUE, BLUE],
        "{:.3f}",
    )
    style(
        latency,
        "Median request latency · batch 1",
        "Milliseconds · host tensor to host logits",
    )
    bars(
        kernel,
        ["PyTorch eager", "CUDA scalar", "CUDA four-pixel"],
        [kernels["16"][k]["kernel_us_per_call"] for k in ("eager", "scalar", "four")],
        [BLUE, BLUE, TEAL],
        "{:.2f}",
    )
    style(
        kernel,
        "RGB preprocessing · batch 16",
        "Microseconds · summed GPU kernel duration",
    )
    for i, key in enumerate(["torch-eager", "torch-four", "trt-fp16-four"]):
        run = decode["request_ms"][key]
        replay.plot([run["p50"], run["p95"]], [i, i], color=GRID, lw=3)
        replay.scatter(
            run["p50"],
            i,
            color=TEAL,
            marker="o",
            zorder=3,
            label="Median" if i == 0 else "",
        )
        replay.scatter(
            run["p95"],
            i,
            color=CLAY,
            marker="s",
            zorder=3,
            label="P95" if i == 0 else "",
        )
    replay.set(
        yticks=range(3),
        yticklabels=["PyTorch eager", "PyTorch + fused", "TensorRT + fused"],
        xlim=(0, 260),
    )
    replay.invert_yaxis()
    replay.legend(
        frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.52, -0.36)
    )
    style(
        replay,
        "Original AVI decode to result",
        "Milliseconds · 54 requests per configuration",
    )
    fig.text(
        0.045,
        0.018,
        "The timed FP16 plan scored 394/432 versus 395/432 for FP32. "
        "Decode-to-result differences were unresolved by the paired recording bootstrap.",
        color=MUTED,
        size=9,
    )
    fig.savefig(ASSETS / "inference.png", dpi=185)
    plt.close(fig)


def learning_and_resources():
    study = read("perception/study.json")
    power = read("acceleration/sustained.json")
    stream = [
        read(f"deployment/stream-{backend}.json")
        for backend in ("torch-fp32", "tensorrt-fp16")
    ]
    fig, axes = canvas(
        "Learning quality and deployment resources",
        "Actor-disjoint KTH evaluation and two distinct workstation GPU workloads",
    )
    accuracy, effects, energy, telemetry = axes
    names = ["Baseline", "Random +48", "Targeted +48"]
    bars(
        accuracy,
        names,
        [
            100 * study["models"][k]["accuracy"]
            for k in ("baseline", "random", "targeted")
        ],
        [BLUE, BLUE, TEAL],
        "{:.1f}%",
    )
    accuracy.set_xlim(0, 105)
    style(accuracy, "Perception accuracy", "Percent · 432 frozen test clips")
    contrast = study["targeted_minus"]["random"]
    for i, (key, color) in enumerate([("overall", TEAL), ("failure_class", CLAY)]):
        row = contrast[key]
        mid = 100 * row["difference"]
        low, high = 100 * np.asarray(row["subject_bootstrap_95"])
        effects.errorbar(
            mid, i, xerr=[[mid - low], [high - mid]], capsize=4, fmt="o", color=color
        )
    effects.axvline(0, color=MUTED, ls="--", lw=1)
    effects.set(
        yticks=[0, 1],
        yticklabels=["All actions", "Waving recall"],
        xlim=(-9, 9),
        ylim=(1.6, -0.6),
    )
    style(
        effects,
        "Targeted minus random",
        "Percentage points · paired 95% actor bootstrap",
    )
    bars(
        energy,
        ["PyTorch eager", "TensorRT + fused"],
        [1000 * power[k]["joules_per_clip"] for k in ("torch-eager", "trt-fp16-four")],
        [BLUE, TEAL],
        "{:.2f}",
    )
    style(energy, "Saturated GPU energy", "Millijoules per clip · 30 s batch-one runs")
    for run, name, color, line in zip(
        stream,
        ["PyTorch FP32", "TensorRT FP16"],
        [BLUE, TEAL],
        ["-", "--"],
        strict=True,
    ):
        points = [
            row for row in run["telemetry"]["samples"] if row["power.draw"] is not None
        ]
        telemetry.plot(
            [p["seconds"] for p in points],
            [p["power.draw"] for p in points],
            color=color,
            linewidth=1.25,
            linestyle=line,
            label=name,
        )
    style(telemetry, "Paced robot replay · board power", "Watts", horizontal=False)
    telemetry.set_xlabel("Elapsed seconds from start of monitoring")
    telemetry.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, ncols=2
    )
    fig.text(
        0.045,
        0.018,
        "Training intervals condition on one seed and acquisition draw. Board power includes idle "
        "and other board activity. Saturated and paced runs have different duty cycles.",
        color=MUTED,
        size=9,
    )
    fig.savefig(ASSETS / "learning-resources.png", dpi=185)
    plt.close(fig)


def social():
    fig = plt.figure(figsize=(12.8, 6.4), facecolor="#102831")
    fig.text(
        0.07,
        0.85,
        "VIDEO DATA  /  PERCEPTION SYSTEMS",
        color="#8dddd0",
        size=13,
        weight="bold",
    )
    fig.text(
        0.067,
        0.56,
        "Multimodal Video\nIntelligence",
        color="white",
        size=48,
        weight="bold",
        linespacing=1.0,
    )
    fig.text(
        0.07,
        0.445,
        "Video retrieval, failure-driven training and GPU inference",
        color="#d3e4e7",
        size=16,
    )
    study = read("perception/study.json")
    backends = read("acceleration/backends.json")
    count = study["split_counts"]["test"]
    accuracy = study["models"]["targeted"]["accuracy"]
    throughput = backends["benchmark"]["16"]
    speedup = (
        throughput["trt-fp16"]["clips_per_s"] / throughput["torch-fp32"]["clips_per_s"]
    )
    for x, metric, label in [
        (0.07, f"{round(accuracy * count)}/{count}", "Held-out clips correct"),
        (0.405, f"{speedup:.2f}×", "Batch-16 throughput · TensorRT FP16 vs. PyTorch FP32"),
    ]:
        fig.text(x, 0.218, metric, color="#8dddd0", size=29, weight="bold")
        fig.text(x, 0.15, label, color="white", size=13)
    fig.savefig(ASSETS / "social-preview.png", dpi=100)
    plt.close(fig)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )
    inference()
    learning_and_resources()
    social()


if __name__ == "__main__":
    main()
