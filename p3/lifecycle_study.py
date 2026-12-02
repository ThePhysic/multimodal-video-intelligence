"""Exercise release registration, retrospective labels, deployment, and rollback."""

import json
import uuid
from pathlib import Path

import torch

from .artifacts import read_rows, write_json
from .monitor import compare_distributions, reconcile, replay_split
from .registry import Registry
from .release import register
from .sdk import Perception


def run(root):
    torch.set_num_threads(2)
    registry = Registry(root / "work/registry")
    baseline, targeted = (register(root, name) for name in ("baseline", "targeted"))
    directory = root / "work/deployment" / uuid.uuid4().hex
    registry.promote(baseline)
    base_log, new_log = directory / "baseline.jsonl", directory / "targeted.jsonl"
    replay_split(Perception(registry), root, "dev", base_log)
    result = reconcile(root, base_log, export_failures=True)
    study = json.loads((root / "reports/perception/study.json").read_text())
    failures = set(result["failure_ids"])
    query_ids = set(study["failure"]["development_queries"])
    if not query_ids.issubset(failures):
        raise ValueError(
            "deployed baseline failed to reproduce development failure queries"
        )
    registry.promote(targeted)
    replay_split(Perception(registry, backend="onnx"), root, "dev", new_log)
    comparison = reconcile(root, new_log)
    rollback = registry.promote()
    if rollback != baseline:
        raise RuntimeError("rollback did not restore previous deployment")
    registry.promote(targeted)
    before = {r["clip_id"]: r for r in read_rows(base_log)}
    after = {r["clip_id"]: r for r in read_rows(new_log)}
    rows = [r for r in read_rows(root / "work/clips.jsonl") if r["split"] == "dev"]
    write_json(
        root / "reports/deployment/development_predictions.json",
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
        "rolled_back_to": rollback,
        "active": registry.get(),
        "representative_event": read_rows(new_log)[0],
    }
    write_json(root / "reports/deployment/lifecycle.json", report)
    return report


if __name__ == "__main__":
    print(run(Path.cwd())["active"]["version"])
