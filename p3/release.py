"""Package and register compact reference artifacts from one measured study."""

import argparse
import gzip
import json
import tempfile
from pathlib import Path

from .artifacts import atomic_bytes, file_digest, scoped, write_json
from .registry import Registry


def pack(root):
    study = root / "reports/perception/study.json"
    report = json.loads(study.read_text())
    destination = root / "release/kth-v1"
    entries = {}
    for arm, key in report["manifests"].items():
        checkpoint = root / "work/models" / f"{arm}.pt"
        if file_digest(checkpoint) != report["checkpoints"][arm]:
            raise ValueError(f"{arm} checkpoint does not match the study")
        atomic_bytes(destination / checkpoint.name, checkpoint.read_bytes())
        data = root / "work/datasets" / f"{key}.json"
        atomic_bytes(
            destination / f"{arm}.json.gz", gzip.compress(data.read_bytes(), mtime=0)
        )
    atomic_bytes(
        destination / "study.json.gz", gzip.compress(study.read_bytes(), mtime=0)
    )
    atomic_bytes(
        destination / "targeted.onnx", (root / "work/models/targeted.onnx").read_bytes()
    )
    for path in sorted(destination.iterdir()):
        if path.name != "checksums.json":
            entries[path.name] = file_digest(path)
    write_json(destination / "checksums.json", entries)


def register(root, arm):
    directory = root / "release/kth-v1"
    checksums = json.loads((directory / "checksums.json").read_text())
    for name, value in checksums.items():
        if file_digest(scoped(directory, name)) != value:
            raise ValueError(f"reference artifact checksum mismatch: {name}")
    reg = Registry(root / "work/registry")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("study", arm):
            (tmp / (name + ".json")).write_bytes(
                gzip.decompress((directory / (name + ".json.gz")).read_bytes())
            )
        return reg.register(
            directory / f"{arm}.pt",
            tmp / "study.json",
            tmp / f"{arm}.json",
            directory / "targeted.onnx" if arm == "targeted" else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "register"])
    parser.add_argument(
        "--arm", choices=["baseline", "random", "targeted"], default="targeted"
    )
    args = parser.parse_args()
    if args.action == "pack":
        pack(Path.cwd())
    else:
        print(register(Path.cwd(), args.arm))
