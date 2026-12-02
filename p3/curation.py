"""Immutable, content-addressed clip manifests for selection and training."""

import json
from collections import Counter
from pathlib import Path

from .artifacts import atomic_bytes, digest, file_digest, scoped, write_json


def check_splits(rows):
    if not rows:
        raise ValueError("empty corpus")
    ids = set()
    groups = {}
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("clip_id", "recording_id", "subject")):
            raise ValueError("missing clip, recording or subject identity for split validation")
        if row["clip_id"] in ids:
            raise ValueError(f"duplicate clip ID {row['clip_id']}")
        ids.add(row["clip_id"])
        split = row["split"]
        if split not in {"train", "dev", "test"}:
            raise ValueError(f"unknown split {split}")
        for key in ("recording_id", "subject", "source_sha256", "frames_sha256"):
            if key not in row:
                continue
            identity = (key, row[key])
            if groups.setdefault(identity, split) != split:
                raise ValueError(
                    f"cross-split leakage: {key} crosses splits ({row[key]})"
                )


def export_dataset(root: Path, rows, selection, *, parent=None) -> Path:
    rows = sorted(rows, key=lambda row: row["clip_id"])
    clips = []
    for row in rows:
        pixels = scoped(root, row["frames_path"])
        actual = file_digest(pixels)
        if row.get("frames_sha256", actual) != actual:
            raise ValueError(f"source clip changed after processing: {row['clip_id']}")
        clips.append({**row, "frames_sha256": actual})
    check_splits(clips)
    payload = {
        "schema": "p3.clip-dataset/v1",
        "license": "KTH Action Database, non-commercial use",
        "label_origin": "KTH publisher, person-disjoint protocol",
        "selection": selection,
        "parent": parent,
        "clips": clips,
        "quality": {
            "count": len(rows),
            "by_label": dict(Counter(row["label"] for row in rows)),
            "subjects": sorted({row["subject"] for row in rows}),
        },
    }
    identity = digest(payload)
    path = root / "work" / "datasets" / f"{identity}.json"
    write_json(path, {"sha256": identity, **payload})
    return path


def open_manifest(root: Path, manifest: Path):
    """Read the identity, metadata and clips from one verified snapshot."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    claimed = data.pop("sha256")
    if digest(data) != claimed or data.get("schema") != "p3.clip-dataset/v1":
        raise ValueError("dataset manifest failed integrity check")
    check_splits(data["clips"])
    for row in data["clips"]:
        if file_digest(scoped(root, row["frames_path"])) != row["frames_sha256"]:
            raise ValueError(f"clip content changed: {row['clip_id']}")
    return {**data, "sha256": claimed}


def open_dataset(root: Path, manifest: Path):
    return open_manifest(root, manifest)["clips"]


def export_parquet(root: Path, manifest: Path):
    """Produce a standard columnar clip table from a verified curated dataset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata = open_manifest(root, manifest)
    dataset_id = metadata["sha256"]
    table = pa.Table.from_pylist(metadata["clips"]).replace_schema_metadata(
        {
            b"p3.dataset_sha256": dataset_id.encode(),
            b"p3.license": metadata["license"].encode(),
            b"p3.selection": json.dumps(metadata["selection"], sort_keys=True).encode(),
        }
    )
    stream = pa.BufferOutputStream()
    pq.write_table(table, stream, compression="zstd")
    destination = root / "work/datasets" / (dataset_id + ".parquet")
    atomic_bytes(destination, stream.getvalue().to_pybytes())
    return destination
