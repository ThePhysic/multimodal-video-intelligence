"""Reproduce one semantic query, observed failure, training dataset and prediction."""

import json
from pathlib import Path

import torch

from .artifacts import atomic_bytes, file_digest, read_rows, scoped, write_json
from .curation import export_dataset, open_dataset
from .perception import read_clip
from .registry import Registry
from .sdk import Perception
from .viewer import clip_mp4
from .vision import SearchIndex


def run(root):
    torch.set_num_threads(2)
    registry = Registry(root / "work/registry")
    lifecycle = json.loads((root / "reports/deployment/lifecycle.json").read_text())
    baseline = Perception(registry, version=lifecycle["baseline"]["model_version"])
    deployed = Perception(
        registry, version=lifecycle["active"]["version"], backend="onnx"
    )
    study = json.loads(registry.verified(deployed.record["study"]).read_text())
    failure = study["failure"]
    taxonomy = json.loads((root / "configs/vision.json").read_text())
    query = next(
        q["text"]
        for q in taxonomy["queries"]
        if q.get("action") == failure["true_class"] and "scene" not in q
    )
    index = SearchIndex(root / "work/vision/index")
    hits = index.search(query, split="dev", limit=len(index.rows))
    failures = set(lifecycle["verified_development_queries"])
    rank, hit = next(
        (i, r) for i, r in enumerate(hits, start=1) if r["clip_id"] in failures
    )
    if index.meta["manifest_sha256"] != study["source_manifest_sha256"]:
        raise ValueError("search index and perception study used different corpora")
    corpus = {r["clip_id"]: r for r in read_rows(root / "work/clips.jsonl", expected_sha256=index.meta["manifest_sha256"])}
    row = corpus[hit["clip_id"]]
    if file_digest(scoped(root, row["source_path"])) != row["source_sha256"]:
        raise ValueError("query source changed")
    rgb = read_clip(scoped(root, row["frames_path"]), expected_sha256=row["frames_sha256"]).numpy()
    base_result, new_result = baseline.predict(rgb), deployed.predict(rgb)
    if (
        row["label"] != failure["true_class"]
        or base_result["label"] != failure["mistaken_class"]
    ):
        raise RuntimeError("deployed baseline no longer reproduces this failure")
    media = root / "work/flagship/query-clip.mp4"
    atomic_bytes(media, clip_mp4(root, row))
    manifest_path = registry.verified(deployed.record["manifest"])
    expected = json.loads(manifest_path.read_text())
    verified = open_dataset(root, manifest_path)
    rebuilt = export_dataset(
        root,
        [corpus[r["clip_id"]] for r in verified],
        expected["selection"],
        parent=expected["parent"],
    )
    if rebuilt.stem != deployed.record["dataset_id"]:
        raise ValueError(
            "reconstructed selection produced a different training dataset"
        )
    if any(r["clip_id"] == row["clip_id"] for r in verified):
        raise ValueError("development query leaked into training")
    result = {
        "semantic_query": query,
        "rank_among_development_clips": rank,
        "retrieved": hit,
        "source": row,
        "preview": media.relative_to(root).as_posix(),
        "preview_sha256": file_digest(media),
        "baseline_prediction": base_result,
        "updated_prediction": new_result,
        "updated_deployment": deployed.record,
        "dataset_sha256_reproduced": rebuilt.stem,
        "training_examples": len(verified),
        "newly_acquired": len(study["acquired"]["targeted"]),
        "frozen_test": study["models"],
        "observation_in_training": False,
    }
    write_json(root / "reports/deployment/flagship.json", result)
    return result


if __name__ == "__main__":
    result = run(Path.cwd())
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "semantic_query",
                    "rank_among_development_clips",
                    "preview",
                    "dataset_sha256_reproduced",
                    "baseline_prediction",
                    "updated_prediction",
                )
            },
            indent=2,
        )
    )
