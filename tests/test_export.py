import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from p3.curation import check_splits, export_dataset, export_parquet, open_manifest


def test_exported_table_uses_verified_clip_bytes(tmp_path):
    np.save(tmp_path / "clip.npy", np.zeros((8, 64, 64, 3), np.uint8))
    row = {
        "clip_id": "clip",
        "recording_id": "episode",
        "subject": "actor",
        "split": "train",
        "frames_path": "clip.npy",
        "label": "walking",
        "start_s": 1.0,
        "end_s": 3.0,
    }
    manifest = export_dataset(tmp_path, [row], {"method": "reviewed clips"})
    table = pq.read_table(export_parquet(tmp_path, manifest))
    assert table.schema.metadata[b"p3.dataset_sha256"].decode() == manifest.stem
    assert open_manifest(tmp_path, manifest)["sha256"] == manifest.stem
    assert table.to_pylist() == json.loads(manifest.read_text())["clips"]
    (tmp_path / "clip.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        export_parquet(tmp_path, manifest)


def test_export_detects_identical_tensors_across_actor_splits(tmp_path):
    rows = []
    for actor, split in (("one", "train"), ("two", "test")):
        path = tmp_path / f"{actor}.npy"
        np.save(path, np.zeros((8, 64, 64, 3), np.uint8))
        rows.append(
            {
                "clip_id": actor,
                "recording_id": actor,
                "subject": actor,
                "split": split,
                "frames_path": path.name,
                "label": "walking",
            }
        )
    with pytest.raises(ValueError, match="frames_sha256 crosses"):
        export_dataset(tmp_path, rows, {})
    assert not (tmp_path / "work/datasets").exists()


@pytest.mark.parametrize("key", ["subject", "recording_id", "clip_id"])
def test_split_isolation_requires_group_identities(key):
    row = dict(clip_id="one", subject="actor", recording_id="source", split="train")
    row.pop(key)
    with pytest.raises(ValueError, match="identity"):
        check_splits([row])


def test_parquet_uses_one_manifest_snapshot(tmp_path, monkeypatch):
    from p3 import curation

    np.save(tmp_path / "clip.npy", np.zeros((8, 64, 64, 3), np.uint8))
    row = {
        "clip_id": "c",
        "subject": "actor",
        "split": "train",
        "frames_path": "clip.npy",
        "label": "walking",
        "recording_id": "episode",
    }
    first = export_dataset(tmp_path, [row], {"query": "one"})
    second = export_dataset(tmp_path, [row], {"query": "two"})
    current = tmp_path / "current.json"
    current.write_bytes(first.read_bytes())
    file_digest = curation.file_digest

    def change_current(path):
        current.write_bytes(second.read_bytes())
        return file_digest(path)

    monkeypatch.setattr(curation, "file_digest", change_current)
    table = pq.read_table(export_parquet(tmp_path, current))
    assert table.schema.metadata[b"p3.dataset_sha256"] == first.stem.encode()
    assert json.loads(table.schema.metadata[b"p3.selection"]) == {"query": "one"}
