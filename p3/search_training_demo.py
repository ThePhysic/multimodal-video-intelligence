"""Exercise an arbitrary search export through training, validation and registry."""

from pathlib import Path

from .adapt import adapt
from .artifacts import read_rows, scoped, write_json
from .curation import export_dataset
from .perception import read_clip
from .registry import Registry
from .sdk import Perception
from .vision import SearchIndex


def run(root):
    index = SearchIndex(root / "work/vision/index")
    catalog = {
        r["clip_id"]: r
        for r in read_rows(
            root / "work/clips.jsonl", expected_sha256=index.meta["manifest_sha256"]
        )
    }
    # Balance predicted action tags; final training labels still come from the publisher.
    queries = [
        "a person putting their hands together repeatedly",
        "someone waving their arms",
        "someone walking",
    ]
    requests, ids = [], []
    for text, action in zip(
        queries, ("handclapping", "handwaving", "walking"), strict=True
    ):
        hits = index.search(text, action=action, split="train", limit=8)
        ids.extend(r["clip_id"] for r in hits)
        requests.append(
            {"text": text, "predicted_action": action, "split": "train", "limit": 8}
        )
    selected = [catalog[id_] for id_ in dict.fromkeys(ids)]
    path = export_dataset(
        root,
        selected,
        {
            "method": "hybrid queries",
            "requests": requests,
            "annotation_version": index.rows[0]["annotation_version"],
            "ranked_ids": ids,
        },
    )
    run = adapt(root, path, epochs=2)
    directory = Path(run["directory"])
    registry = Registry(root / "work/registry")
    version = registry.register(
        directory / "model.pt",
        directory / "study.json",
        directory / "manifest.json",
        directory / "model.onnx",
    )
    sdk = Perception(registry, version=version, backend="onnx")
    sample = next(r for r in catalog.values() if r["split"] == "dev")
    event = sdk.predict(
        read_clip(
            scoped(root, sample["frames_path"]), expected_sha256=sample["frames_sha256"]
        ).numpy()
    )
    evidence = {
        "searches": requests,
        "selection_manifest": path.stem,
        "training_clips": len(selected),
        "training_run": run["run"],
        "registered_version": version,
        "dev_metrics": registry.get(version)["metrics"],
        "inference": {
            **event,
            "clip_id": sample["clip_id"],
            "source_sha256": sample["source_sha256"],
        },
    }
    write_json(root / "reports/deployment/search-to-training.json", evidence)
    return evidence


if __name__ == "__main__":
    print(run(Path.cwd())["registered_version"])
