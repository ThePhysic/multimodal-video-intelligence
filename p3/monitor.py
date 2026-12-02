"""Replay registered deployments and attach reference labels retrospectively."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .artifacts import exclusive_text_output, read_rows, scoped
from .curation import check_splits, export_dataset
from .perception import CLASSES, read_clip


def replay_split(sdk, root: Path, split: str, output: Path, *, expected_catalog=None):
    corpus = read_rows(root / "work/clips.jsonl", expected_sha256=expected_catalog)
    check_splits(corpus)
    rows = [r for r in corpus if r["split"] == split]
    if not rows:
        raise ValueError("no matching observations")
    with exclusive_text_output(output) as log:
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            pixels = np.stack(
                [
                    read_clip(
                        scoped(root, r["frames_path"]),
                        expected_sha256=r["frames_sha256"],
                    ).numpy()
                    for r in batch
                ]
            )
            for row, prediction in zip(batch, sdk.predict_batch(pixels), strict=True):
                log.write(
                    json.dumps(
                        {
                            "clip_id": row["clip_id"],
                            "source_sha256": row["source_sha256"],
                            "start_s": row["start_s"],
                            "end_s": row["end_s"],
                            "frames_sha256": row["frames_sha256"],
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
    rows = read_rows(root / "work/clips.jsonl")
    check_splits(rows)
    corpus = {r["clip_id"]: r for r in rows}
    content = log.read_bytes()
    log_sha256 = hashlib.sha256(content).hexdigest()
    observations = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not observations:
        raise ValueError("no observations to reconcile")
    versions = {r["model_version"] for r in observations}
    ids = [r["clip_id"] for r in observations]
    if len(versions) != 1 or len(set(ids)) != len(ids):
        raise ValueError("require one version and one observation per clip")
    failures = []
    for obs in observations:
        row = corpus[obs["clip_id"]]
        if (
            obs["source_sha256"] != row["source_sha256"]
            or obs["start_s"] != row["start_s"]
            or any(obs[k] != row[k] for k in ("end_s", "frames_sha256") if k in obs)
            or obs["label"] not in CLASSES
        ):
            raise ValueError("observation and corpus disagree")
        if row["label"] != obs["label"]:
            failures.append(row)
    result = {
        "model_version": next(iter(versions)),
        "evaluated": len(observations),
        "accuracy": 1 - len(failures) / len(observations),
        "errors": len(failures),
        "label_source": "publisher",
        "observation_log_sha256": log_sha256,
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
                "observations_sha256": log_sha256,
                "purpose": "development queries; preserve original split",
            },
        )
        result["manifest"] = manifest.stem
    return result
