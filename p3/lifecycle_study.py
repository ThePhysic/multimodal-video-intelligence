"""Exercise release registration, retrospective labels, deployment, and rollback."""

import json
import uuid
from pathlib import Path

import torch

from .artifacts import file_digest, read_rows, write_json
from .monitor import compare_distributions, reconcile, replay_split
from .registry import Registry
from .release import register
from .sdk import Perception


def run(root):
    torch.set_num_threads(2)
    registry = Registry(root / "work/registry")
    baseline, targeted = (register(root, name) for name in ("baseline", "targeted"))
    record = registry.get(targeted)
    study = json.loads(registry.verified(record["study"]).read_text())
    catalog = study["source_manifest_sha256"]
    directory = root / "work/deployment" / uuid.uuid4().hex
    registry.promote(baseline)
    base_log, new_log = directory / "baseline.jsonl", directory / "targeted.jsonl"
    replay_split(
        Perception(registry, version=baseline),
        root,
        "dev",
        base_log,
        expected_catalog=catalog,
    )
    result = reconcile(root, base_log, export_failures=True)
    failures = set(result["failure_ids"])
    query_ids = set(study["failure"]["development_queries"])
    if not query_ids.issubset(failures):
        raise ValueError(
            "deployed baseline failed to reproduce development failure queries"
        )
    registry.promote(targeted)
    replay_split(
        Perception(registry, version=targeted, backend="onnx"),
        root,
        "dev",
        new_log,
        expected_catalog=catalog,
    )
    comparison = reconcile(root, new_log)
    rollback = registry.promote()
    if rollback != baseline:
        raise RuntimeError("rollback did not restore previous deployment")
    registry.promote(targeted)
    before = {r["clip_id"]: r for r in read_rows(base_log)}
    after = {r["clip_id"]: r for r in read_rows(new_log)}
    rows = [
        r
        for r in read_rows(root / "work/clips.jsonl", expected_sha256=catalog)
        if r["split"] == "dev"
    ]
    predictions_path = root / "reports/deployment/development_predictions.json"
    write_json(
        predictions_path,
        [
            {
                "clip_id": r["clip_id"],
                "label": r["label"],
                "baseline": {
                    k: before[r["clip_id"]][k]
                    for k in ("label", "confidence", "model_version")
                },
                "targeted": {
                    k: after[r["clip_id"]][k]
                    for k in ("label", "confidence", "model_version")
                },
            }
            for r in rows
        ],
    )
    report = {
        "baseline": result,
        "targeted": comparison,
        "prediction_drift_same_development_inputs": compare_distributions(
            list(before.values()), list(after.values())
        ),
        "verified_development_queries": sorted(query_ids),
        "development_predictions_sha256": file_digest(predictions_path),
        "rolled_back_to": rollback,
        "active": registry.get(),
        "representative_event": read_rows(new_log)[0],
    }
    write_json(root / "reports/deployment/lifecycle.json", report)
    return report


if __name__ == "__main__":
    print(run(Path.cwd())["active"]["version"])
