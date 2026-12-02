"""Render the annotation and retrieval study from the recorded measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def render(path, out):
    data = json.loads(path.read_text())
    models = {"teacher": "CLIP", "student": "TinyCLIP"}
    variants = {
        "single_middle_frame": "Middle frame",
        "mean_of_frames": "Frame mean",
        "adapter_repeated_middle_frame": "Adapted, repeated middle frame",
        "temporal_adapter": "Adapted, eight frames",
    }

    def acc(role, variant, axis):
        return data[f"{role}_{variant}"][axis]["accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained")
    colors = {"teacher": "#005f73", "student": "#b4500a"}
    for role, name in models.items():
        axis = axes[0]
        axis.plot(
            range(4),
            [100 * acc(role, v, "action") for v in variants],
            marker="o",
            color=colors[role],
            label=name,
        )
        axis = axes[1]
        cost = data[f"{role}_annotation_cost"]["median_wall_seconds_per_video_hour"]
        quality = acc(role, "temporal_adapter", "action") * 100
        axis.scatter([cost], [quality], s=65, color=colors[role])
        axis.annotate(
            name,
            (cost, quality),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
    axes[0].set_xticks(
        range(4), ["Single", "Mean", "Repeat\n+ adapter", "Eight\n+ adapter"]
    )
    axes[0].set_ylabel("Held-out action accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Annotation seconds per video hour")
    axes[1].set_ylabel("Held-out action accuracy (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_xlim(
        left=0,
        right=1.2
        * max(
            data[f"{r}_annotation_cost"]["median_wall_seconds_per_video_hour"]
            for r in models
        ),
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    out.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "p3-vision"
    fig.savefig(out / "vision-quality-cost.svg", metadata={"Date": None})
    plt.close(fig)

    n = data["clip_counts"]
    lines = [
        "# Visual annotation, adaptation and retrieval",
        f"The corpus supplied {n['train']} training, {n['dev']} development and {n['test']} test clips. "
        "The split holds out entire actors. The annotation study uses five text prompts for action and setting.",
        "![Held-out action accuracy and wall time for two annotation models](vision-quality-cost.svg)",
        "| Encoder | Clip representation | Action accuracy (95% actor bootstrap) | Action macro F1 | Setting accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for role, name in models.items():
        for k, label in variants.items():
            pair = data[f"{role}_{k}"]
            lo, hi = pair["action"]["accuracy_ci95_actor_bootstrap"]
            lines.append(
                f"| {name} | {label} | {pair['action']['accuracy']:.1%} ({lo:.1%}–{hi:.1%}) | "
                f"{pair['action']['macro_f1']:.3f} | {pair['scene']['accuracy']:.1%} |"
            )
    p = data["pseudo_labels"]
    lines += [
        "",
        f"The teacher trained its {data['teacher_trainable_adapter_parameters']:,}-parameter adapter on "
        f"{len(p['fit_actors'])} actors. It generated independent soft targets on a further {len(p['distillation_actors'])} "
        f"training actors. The development-selected action and setting thresholds were "
        f"{p['thresholds_action_scene'][0]:.2f} and {p['thresholds_action_scene'][1]:.2f}. "
        f"{p['accepted']} of {p['pool_clips']} candidate clips passed both thresholds. "
        f"An audit against training-actor publisher labels found {p['audit_accuracy_train_only'][0]:.1%} action "
        f"and {p['audit_accuracy_train_only'][1]:.1%} setting agreement in accepted clips.",
        "",
        "## Annotation cost",
        "",
        f"The {data['device_name']} ran both encoders on the same clip sample after warm-up. "
        "The measured boundary begins at the cached RGB array and ends at taxonomy probabilities. "
        "Wall time includes file access, preprocessing, device transfers and adapter execution.",
        "",
        "| Model | Encoder parameters | Timed clips | Median wall seconds/video hour | Peak PyTorch device allocation |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for role, name in models.items():
        cost = data[f"{role}_annotation_cost"]
        peak = cost["peak_allocated_cuda_bytes"]
        lines.append(
            f"| {name} | {data[f'{role}_parameter_count']:,} | {cost['clips']} | "
            f"{cost['median_wall_seconds_per_video_hour']:.2f} | {str(round(peak / 1024**2)) + ' MiB' if peak else 'unavailable'} |"
        )
    lines += [
        "",
        "## Retrieval on held-out clips",
        "",
        "The seven queries have relevance judgments derived from the publisher's action and scenario labels. "
        "Structured matching uses predicted tags. AP uses every relevant clip in the denominator. "
        "Each cell gives average precision and precision at five.",
        "",
        "| Query | Relevant | Semantic | Structured | Hybrid |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for q in data["retrieval"]:
        cells = [
            f"{q['measurements'][m]['ap']:.3f} / {q['measurements'][m]['p_at_5']:.2f}"
            for m in ("semantic", "structured", "hybrid")
        ]
        lines.append(
            f"| {q['query']['text']} | {q['relevant_test_clips']} | "
            + " | ".join(cells)
            + " |"
        )
    averages = [
        mean(q["measurements"][m]["ap"] for q in data["retrieval"])
        for m in ("semantic", "structured", "hybrid")
    ]
    lines += [
        "",
        f"Mean AP across these queries was {averages[0]:.3f} for semantic search, "
        f"{averages[1]:.3f} for structured search and {averages[2]:.3f} for hybrid search.",
        "",
        "The small vocabulary, staged human activities and shared actor backgrounds limit generalization. "
        "An actor-resampled accuracy interval describes uncertainty across the test cohort. "
        "These observations do not establish accuracy on deployment camera feeds.",
        "",
        f"Index generation `{data['generation']}`. "
        "[Machine-readable results](vision-results.json) · [Model revisions, study protocol and reproduction](../docs/annotation.md)",
    ]
    # Keep tables contiguous while separating introductory prose.
    lines[1:1] = [""]
    lines[3:3] = [""]
    lines[5:5] = [""]
    (out / "vision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path("reports/vision-results.json"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    render(a.report, a.out)
