"""Verified, local acquisition of the non-commercial KTH Actions corpus."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from .artifacts import atomic_bytes, file_digest as digest


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data-kth.json"
RAW = Path("work/raw")
NAME = re.compile(
    r"(?P<id>person(?P<subject>\d\d)_(?P<action>[a-z]+)_d(?P<scenario>[1-4]))"
)


def config_at(root: Path, source_default: Path) -> dict:
    path = root / "configs" / source_default.name
    if not path.is_file():
        path = source_default
    if not path.is_file():
        raise FileNotFoundError(
            f"Run from the research checkout or pass its path with --root ({path.name})"
        )
    return json.loads(path.read_text())


def fetch(path: Path, url: str, checksum: str) -> None:
    if path.is_file() and digest(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        candidate = Path(temp.name)
    try:
        with urlopen(url, timeout=150) as response, candidate.open("wb") as output:
            shutil.copyfileobj(response, output)
        if digest(candidate) != checksum:
            raise ValueError(f"Source checksum mismatch for {url}")
        os.replace(candidate, path)
    finally:
        candidate.unlink(missing_ok=True)


def extract_videos(root: Path, path: Path) -> None:
    with ZipFile(path) as archive:
        for member in archive.infolist():
            # Whitelist publisher AVI basenames. Never write an archive path.
            basename = Path(member.filename).name
            match = NAME.fullmatch(basename.removesuffix("_uncomp.avi"))
            if not basename.endswith("_uncomp.avi") or not match:
                continue
            if match["action"] != path.stem:
                raise ValueError(f"Unexpected class in {path}: {basename}")
            with archive.open(member) as source:
                # ZIP reader also verifies the member CRC on complete read.
                data = source.read()
            target = root / RAW / path.stem / basename
            if (
                not target.is_file()
                or digest(target) != hashlib.sha256(data).hexdigest()
            ):
                atomic_bytes(target, data)


def acquire(root: Path) -> None:
    config = config_at(root, CONFIG)
    for name, checksum in config["sha256"].items():
        path = root / RAW / name
        fetch(path, config["homepage"] + name, checksum)
        if path.suffix == ".zip":
            extract_videos(root, path)


def recordings(root: Path) -> list[dict]:
    config = config_at(root, CONFIG)
    protocol = root / RAW / "00sequences.txt"
    protocol_bytes = protocol.read_bytes()
    if (
        hashlib.sha256(protocol_bytes).hexdigest()
        != config["sha256"]["00sequences.txt"]
    ):
        raise ValueError(
            "KTH annotation register differs from the verified publisher file"
        )
    split = {
        f"person{number:02}": group
        for group, subjects in config["split_subjects"].items()
        for number in subjects
    }
    items = []
    for line in protocol_bytes.decode().splitlines():
        match = NAME.match(line)
        if not match or match["action"] not in config["actions"]:
            continue
        name, action = match["id"], match["action"]
        ranges = [
            tuple(map(int, pair))
            for pair in re.findall(r"(\d+)\s*-\s*(\d+)", line[match.end() :])
        ]
        if not ranges:
            if "missing" in line.lower():
                continue
            raise ValueError(f"No publisher frame intervals for {name}: {line}")
        if any(first < 1 or last < first for first, last in ranges):
            raise ValueError(f"Invalid frame intervals for {name}: {ranges}")
        source = RAW / action / (name + "_uncomp.avi")
        items.append(
            dict(
                recording_id=name,
                source_path=source.as_posix(),
                split=split[name[:8]],
                subject=name[:8],
                label=action,
                scenario=int(match["scenario"]),
                scene="indoor" if match["scenario"] == "4" else "outdoor",
                ranges=ranges,
            )
        )
    if len({x["recording_id"] for x in items}) != len(items) or not items:
        raise ValueError("KTH register is empty or contains duplicate recording IDs")
    return items
