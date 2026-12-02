"""Pack or install the compact annotated KTH clip index and trained adapters."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .artifacts import atomic_bytes, digest, file_digest


ARTIFACTS = {
    "vectors.npy": "vectors_sha256",
    "queries.npy": "queries_sha256",
    "rows.jsonl": "rows_sha256",
    "teacher-adapter.pt": "teacher_adapter_sha256",
    "student-adapter.pt": "student_adapter_sha256",
}


def publish_generation(staging, destination):
    published = staging / "published"
    published.mkdir()
    for artifact in list(staging.iterdir()):
        if artifact.is_file():
            artifact.rename(published / artifact.name)
    try:
        published.rename(destination)
    except OSError:
        # Retry a matching immutable generation by repairing incomplete members.
        if not destination.is_dir():
            raise
        for artifact in published.iterdir():
            existing = destination / artifact.name
            if not existing.is_file() or file_digest(existing) != file_digest(artifact):
                os.replace(artifact, existing)


def transfer(source, destination, generation):
    if not re.fullmatch("[0-9a-f]{64}", generation):
        raise ValueError("invalid vision release generation")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        for name in ["index.json", *ARTIFACTS]:
            shutil.copyfile(source / generation / name, stage / name)
        meta = json.loads((stage / "index.json").read_bytes())
        if digest(meta) != generation:
            raise ValueError("vision release metadata digest mismatch")
        for file, key in ARTIFACTS.items():
            if file_digest(stage / file) != meta[key]:
                raise ValueError(f"vision release artifact checksum mismatch: {file}")
        publish_generation(stage, destination / generation)


def install(root, *, activate=False):
    release = root / "release/vision"
    index = root / "work/vision/index"
    generation = (release / "GENERATION").read_text().strip()
    transfer(release, index, generation)
    pointer = index / "CURRENT"
    if activate:
        atomic_bytes(pointer, generation.encode())
    elif not pointer.exists():
        # Publish only if no other writer has activated a generation in the interim.
        with tempfile.NamedTemporaryFile(dir=index, delete=False) as temp:
            staged_pointer = Path(temp.name)
            temp.write(generation.encode())
        try:
            os.link(staged_pointer, pointer)
        except FileExistsError:
            pass
        finally:
            staged_pointer.unlink(missing_ok=True)
    return {
        "installed_generation": generation,
        "active_generation": pointer.read_text().strip(),
    }


def pack(root):
    index = root / "work/vision/index"
    release = root / "release/vision"
    generation = (index / "CURRENT").read_text().strip()
    transfer(index, release, generation)
    atomic_bytes(release / "GENERATION", generation.encode() + b"\n")
    return generation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["install", "pack"], nargs="?", default="install"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--activate",
        action="store_true",
        help="select the shipped index even if another is active",
    )
    args = parser.parse_args()
    result = (
        install(args.root, activate=args.activate)
        if args.command == "install"
        else pack(args.root)
    )
    print(json.dumps(result))
