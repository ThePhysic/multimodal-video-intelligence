import json
from pathlib import Path

import numpy as np
import pytest

from p3 import adapt, efficiency, study
from p3.artifacts import digest, file_digest, write_json
from p3.curation import export_dataset
from p3.perception import CLASSES, SAMPLE_SHAPE, read_clip


def write_catalog(root, rows):
    (root / "work/clips.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "work").mkdir()
    rows = []
    for group, split in (("seed", "train"), ("pool", "train"), ("dev", "dev"), ("test", "test")):
        for i, action in enumerate(CLASSES):
            name = f"{group}-{i}"
            path = tmp_path / f"{name}.npy"
            np.save(path, np.full(SAMPLE_SHAPE, len(rows), dtype=np.uint8))
            rows.append({
                "clip_id": name, "label": action, "frames_path": path.name,
                "frames_sha256": file_digest(path), "source_sha256": digest(group),
                "subject": group, "recording_id": name, "split": split,
            })
    write_catalog(tmp_path, rows)
    cfg = {
        "classes": list(CLASSES), "base_subjects": ["seed"], "pool_subjects": ["pool"],
        "training_seed": 7, "selection_seed": 9, "budget_clips": 2, "batch_size": 3,
        "base_epochs": 1, "update_epochs": 1, "learning_rate": 0.001,
        "bootstrap_seed": 2, "bootstrap_draws": 20,
    }
    write_json(tmp_path / "configs/perception.json", cfg)
    return tmp_path, rows, cfg


def test_adaptation_cache_binds_validation_and_recovers_partial_artifacts(corpus):
    root, rows, _ = corpus
    manifest = export_dataset(root, rows[:3], {"method": "fixture"})
    first = adapt.adapt(root, manifest, epochs=1)
    directory = Path(first["directory"])
    assert adapt.adapt(root, manifest, epochs=1)["cached"]
    original = adapt.verify_run(directory, first["run"])
    (directory / "model.onnx").unlink()
    with pytest.raises(FileNotFoundError):
        adapt.verify_run(directory, first["run"])
    repaired = adapt.adapt(root, manifest, epochs=1)
    assert repaired["run"] == first["run"] and not repaired.get("cached")
    assert adapt.verify_run(directory, first["run"]) == original
    report = json.loads((directory / "study.json").read_text())
    report["models"]["curated"]["accuracy"] = 2.0
    write_json(directory / "study.json", report)
    with pytest.raises(ValueError, match="integrity"):
        adapt.verify_run(directory, first["run"])
    assert adapt.adapt(root, manifest, epochs=1)["validation"]["accuracy"] <= 1.0
    dev_row = next(r for r in rows if r["split"] == "dev")
    dev_row["label"] = "walking"
    write_catalog(root, rows)
    second = adapt.adapt(root, manifest, epochs=1)
    assert second["run"] != first["run"]
    path = root / dev_row["frames_path"]
    np.save(path, np.full(SAMPLE_SHAPE, 240, dtype=np.uint8))
    with pytest.raises(ValueError, match="clip content changed"):
        adapt.adapt(root, manifest, epochs=1)
    with pytest.raises(ValueError, match="clip content changed"):
        read_clip(path, expected_sha256=dev_row["frames_sha256"])


def test_failed_export_preserves_previous_study(corpus, monkeypatch):
    root, _, cfg = corpus
    result = study.run(root, "cpu")
    files = [*sorted((root / "work/models").iterdir()), *sorted((root / "reports/perception").iterdir())]
    hashes = {p: file_digest(p) for p in files}
    assert result["onnx_sha256"] == hashes[root / "work/models/targeted.onnx"]
    assert result["test_predictions_sha256"] == hashes[root / "reports/perception/test_predictions.json"]
    write_json(root / "configs/perception.json", {**cfg, "training_seed": 8})

    def fail(*args, **kwargs):
        raise OSError("export interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(study.torch.onnx, "export", fail)
        with pytest.raises(OSError, match="export interrupted"):
            study.run(root, "cpu")
    assert hashes == {p: file_digest(p) for p in files}

    from p3 import artifacts
    atomic = artifacts.atomic_bytes

    def fail_at_report(path, payload):
        if path == root / "reports/perception/study.json":
            raise OSError("report destination unavailable")
        atomic(path, payload)

    monkeypatch.setattr(artifacts, "atomic_bytes", fail_at_report)
    with pytest.raises(OSError, match="report destination unavailable"):
        study.run(root, "cpu")
    assert hashes == {p: file_digest(p) for p in files}


def test_overlapping_acquisition_actors_rejected_before_training(corpus):
    root, _, cfg = corpus
    write_json(root / "configs/perception.json", {**cfg, "pool_subjects": ["seed", "pool"]})
    with pytest.raises(ValueError, match="disjoint"):
        study.run(root, "cpu")
    assert not (root / "work/models").exists()


def test_training_efficiency_binds_both_sets_and_rejects_changed_seed(corpus):
    root, rows, _ = corpus
    report = efficiency.run(root, "cpu", repeats=1, epochs=1)
    assert report["training_rows_sha256"] == digest(rows[:3])
    assert report["development_rows_sha256"] == digest(rows[6:9])
    uncached, cached = report["runs"]
    assert uncached["loss"] == cached["loss"]
    assert uncached["validation_accuracy"] == cached["validation_accuracy"]
    path = root / "reports/perception/training-efficiency.json"
    previous = file_digest(path)
    np.save(root / rows[0]["frames_path"], np.full(SAMPLE_SHAPE, 240, dtype=np.uint8))
    with pytest.raises(ValueError, match="clip content changed"):
        efficiency.run(root, "cpu", repeats=1, epochs=1)
    assert file_digest(path) == previous
