"""Package and register compact reference artifacts from one measured study."""

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

from .artifacts import publication_lock, publish_files
from .registry import Registry


ARMS = ("baseline", "random", "targeted")
MEMBERS = {"study.json.gz", "targeted.onnx"} | {
    arm + suffix for arm in ARMS for suffix in (".pt", ".json.gz")
}


def _register_snapshot(registry, study, arm, payload):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "study.json").write_bytes(study)
        (tmp / "manifest.json").write_bytes(gzip.decompress(payload[arm + ".json.gz"]))
        (tmp / "model.pt").write_bytes(payload[arm + ".pt"])
        onnx = None
        if arm == "targeted":
            onnx = tmp / "model.onnx"
            onnx.write_bytes(payload["targeted.onnx"])
        return registry.register(
            tmp / "model.pt",
            tmp / "study.json",
            tmp / "manifest.json",
            onnx,
            expected_arm=arm,
        )


def pack(root):
    study = root / "reports/perception/study.json"
    study_bytes = study.read_bytes()
    report = json.loads(study_bytes)
    destination = root / "release/kth-v1"
    payload = {
        "study.json.gz": gzip.compress(study_bytes, mtime=0),
        "targeted.onnx": (root / "work/models/targeted.onnx").read_bytes(),
    }
    for arm in ARMS:
        key = report["manifests"][arm]
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid training dataset identifier")
        checkpoint = root / "work/models" / f"{arm}.pt"
        payload[checkpoint.name] = checkpoint.read_bytes()
        data = root / "work/datasets" / f"{key}.json"
        payload[arm + ".json.gz"] = gzip.compress(data.read_bytes(), mtime=0)
    # Validate all arms and the actual exported graph before replacing any release file.
    with tempfile.TemporaryDirectory() as tmp:
        registry = Registry(Path(tmp))
        for arm in ARMS:
            _register_snapshot(registry, study_bytes, arm, payload)
    with publication_lock(root / "work"):
        if study.read_bytes() != study_bytes:
            raise ValueError("study changed during release packaging")
        checks = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
        payload["checksums.json"] = (
            json.dumps(checks, indent=2, sort_keys=True) + "\n"
        ).encode()
        publish_files({destination / name: data for name, data in payload.items()})


def register(root, arm):
    if arm not in ARMS:
        raise ValueError("unknown release arm")
    directory = root / "release/kth-v1"
    checksums = json.loads((directory / "checksums.json").read_text())
    if set(checksums) != MEMBERS:
        raise ValueError("incomplete or unexpected release checksum inventory")
    payload = {}
    for name, value in checksums.items():
        content = (directory / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != value:
            raise ValueError(f"reference artifact checksum mismatch: {name}")
        payload[name] = content
    return _register_snapshot(
        Registry(root / "work/registry"),
        gzip.decompress(payload["study.json.gz"]),
        arm,
        payload,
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
