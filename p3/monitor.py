"""Replay registered deployments and attach reference labels retrospectively."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .artifacts import file_digest, read_rows, scoped
from .curation import export_dataset
from .perception import CLASSES, read_clip


def replay_split(sdk, root: Path, split: str, output: Path):
    rows = [r for r in read_rows(root / "work/clips.jsonl") if r["split"] == split]
    if not rows:
        raise ValueError("no matching observations")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as log:
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            pixels = np.stack(
                [read_clip(scoped(root, r["frames_path"])).numpy() for r in batch]
            )
            for row, prediction in zip(batch, sdk.predict_batch(pixels), strict=True):
                log.write(
                    json.dumps(
                        {
                            "clip_id": row["clip_id"],
                            "source_sha256": row["source_sha256"],
                            "start_s": row["start_s"],
                            **prediction,
                        }
                    )
                    + "\n"
                )


def compare_distributions(previous, current):
    def frequencies(rows):
        counts = Counter(r["label"] for r in rows)
        x = np.array([counts[c] for c in CLASSES], dtype=float)
        if not x.sum() or x.sum() != len(rows):
            raise ValueError("need known predictions in both windows")
        return x / x.sum()

    p, q = frequencies(previous), frequencies(current)
    mid = (p + q) / 2
    divergence = (
        sum(np.sum(a[a > 0] * np.log2(a[a > 0] / mid[a > 0])) for a in (p, q)) / 2
    )
    return {
        "classes": list(CLASSES),
        "previous": p.tolist(),
        "current": q.tolist(),
        "prediction_js_divergence_bits": float(divergence),
    }


def reconcile(root, log, *, export_failures=False):
    corpus = {r["clip_id"]: r for r in read_rows(root / "work/clips.jsonl")}
    observations = read_rows(log)
    if not observations:
        raise ValueError("no observations to reconcile")
    versions = {r["model_version"] for r in observations}
    ids = [r["clip_id"] for r in observations]
    if len(versions) != 1 or len(set(ids)) != len(ids):
        raise ValueError("require one version and one observation per clip")
    failures = []
    for obs in observations:
        row = corpus[obs["clip_id"]]
        if obs["source_sha256"] != row["source_sha256"] or obs["label"] not in CLASSES:
            raise ValueError("observation and corpus disagree")
        if row["label"] != obs["label"]:
            failures.append(row)
    result = {
        "model_version": next(iter(versions)),
        "evaluated": len(observations),
        "accuracy": 1 - len(failures) / len(observations),
        "errors": len(failures),
        "label_source": "publisher",
        "observation_log_sha256": file_digest(log),
        "failure_ids": [r["clip_id"] for r in failures],
    }
    if export_failures and failures:
        if any(corpus[id_]["split"] == "test" for id_ in ids):
            raise ValueError("frozen test observations cannot be used for curation")
        manifest = export_dataset(
            root,
            failures,
            {
                "method": "confirmed deployment errors",
                "model_version": result["model_version"],
                "observations_sha256": file_digest(log),
                "purpose": "development queries; preserve original split",
            },
        )
        result["manifest"] = manifest.stem
    return result
