import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from p3.curation import export_dataset, export_parquet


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
    assert table.to_pylist() == json.loads(manifest.read_text())["clips"]
    (tmp_path / "clip.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        export_parquet(tmp_path, manifest)
