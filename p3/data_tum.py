"""Register measured RGB, depth and motion capture from TUM's Pioneer 360 sequence."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from decimal import Decimal
from itertools import groupby
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image

from .data_sources import atomic_bytes, config_at, fetch


NAME = "rgbd_dataset_freiburg2_pioneer_360"
URL = f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/{NAME}.tgz"
CONFIG = Path(__file__).resolve().parents[1] / "configs/data-tum.json"


def timed_entries(path: Path, width: int, *, exclude_ambiguous: bool = False):
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != width + 1:
            raise ValueError(f"Malformed row in {path.name}")
        ts = Decimal(parts[0]) * 1_000_000_000
        if not ts.is_finite() or ts != ts.to_integral_value():
            raise ValueError("Timestamp does not fit nanosecond precision")
        entries.append((int(ts), parts[1:]))
    # Report acquisition order anomalies before normalizing the timestamp order.
    out_of_order = sum(a[0] > b[0] for a, b in zip(entries, entries[1:]))
    entries.sort()
    valid, ambiguous = [], []
    for timestamp, group in groupby(entries, key=lambda x: x[0]):
        samples = list(group)
        if len(samples) == 1:
            valid.append(samples[0])
        elif exclude_ambiguous:
            ambiguous.append({"timestamp_ns": timestamp, "excluded_rows": len(samples)})
        else:
            raise ValueError(f"Ambiguous equal timestamps in {path.name}")
    return valid, out_of_order, ambiguous


def nearest(times: list[int], when: int, tolerance: int):
    if tolerance < 0:
        raise ValueError("Time tolerance must be nonnegative")
    index = bisect_left(times, when)
    candidates = range(max(0, index - 1), min(len(times), index + 1))
    best = min(candidates, key=lambda i: (abs(times[i] - when), times[i]), default=None)
    return best if best is not None and abs(times[best] - when) <= tolerance else None


def unpack(root: Path, archive_path: Path) -> Path:
    base = root / "work/raw" / NAME
    with tarfile.open(archive_path, "r|gz") as archive:
        seen = set()
        for member in archive:
            path = PurePosixPath(member.name)
            if path.parts[:1] != (NAME,) or not member.isfile():
                continue
            tail = path.parts[1:]
            meta = len(tail) == 1 and tail[0] in {
                "rgb.txt",
                "depth.txt",
                "groundtruth.txt",
            }
            image = (
                len(tail) == 2
                and tail[0] in {"rgb", "depth"}
                and tail[1].endswith(".png")
            )
            if not (meta or image) or any(
                p in {".", ".."} or "\\" in p or ":" in p for p in tail
            ):
                continue
            if tail in seen or member.size > 10_000_000:
                raise ValueError("Unexpected TUM archive entry")
            seen.add(tail)
            with archive.extractfile(member) as src:
                atomic_bytes(base.joinpath(*tail), src.read())
    return base


def register(root: Path, base: Path, checksum: str, tolerance_ms: int):
    rgb, rgb_ooo, _ = timed_entries(base / "rgb.txt", 1)
    if not rgb:
        raise ValueError("Pioneer recording is missing its RGB timeline")
    depth, depth_ooo, _ = (
        timed_entries(base / "depth.txt", 1)
        if (base / "depth.txt").is_file()
        else ([], 0, [])
    )
    pose, pose_ooo, pose_ambiguous = (
        timed_entries(base / "groundtruth.txt", 7, exclude_ambiguous=True)
        if (base / "groundtruth.txt").is_file()
        else ([], 0, [])
    )
    depth_times, pose_times = [r[0] for r in depth], [r[0] for r in pose]
    rows = []
    base_rel = base.relative_to(root)

    def sensor_path(path, kind):
        rel = PurePosixPath(path)
        if (
            len(rel.parts) != 2
            or rel.parts[0] != kind
            or rel.suffix != ".png"
            or "\\" in path
        ):
            raise ValueError(f"Invalid {kind} reference {path}")
        resolved = base / rel
        if not resolved.is_file():
            raise ValueError(f"Missing sensor observation {path}")
        return (base_rel / rel).as_posix()

    for when, (rgb_path,) in rgb:
        d = nearest(depth_times, when, tolerance_ms * 1_000_000)
        p = nearest(pose_times, when, tolerance_ms * 1_000_000)
        xyzq = [float(v) for v in pose[p][1]] if p is not None else None
        if xyzq and not all(map(math.isfinite, xyzq)):
            raise ValueError("Invalid motion capture pose")
        rows.append(
            dict(
                recording_id=NAME,
                rgb_timestamp_ns=when,
                relative_s=(when - rgb[0][0]) / 1e9,
                rgb_path=sensor_path(rgb_path, "rgb"),
                depth_path=sensor_path(depth[d][1][0], "depth")
                if d is not None
                else None,
                depth_delta_ms=(depth_times[d] - when) / 1e6 if d is not None else None,
                pose_xyz_qxyzw=xyzq,
                mocap_delta_ms=(pose_times[p] - when) / 1e6 if p is not None else None,
                source_sha256=checksum,
            )
        )
    with Image.open(root / rows[0]["rgb_path"]) as rgb_im:
        rgb_size = list(rgb_im.size)
    sample_depth = next((r for r in rows if r["depth_path"]), None)
    if sample_depth is None:
        depth_info = None
    else:
        with Image.open(root / sample_depth["depth_path"]) as depth_im:
            depth_info = {
                "shape": list(np.asarray(depth_im).shape),
                "dtype": str(np.asarray(depth_im).dtype),
            }
    report = dict(
        recording=NAME,
        sha256=checksum,
        sensor_rows=len(rows),
        source_depth=len(depth),
        source_mocap=len(pose) + sum(x["excluded_rows"] for x in pose_ambiguous),
        excluded_mocap_duplicates=pose_ambiguous,
        matched_depth=sum(r["depth_path"] is not None for r in rows),
        matched_mocap=sum(r["pose_xyz_qxyzw"] is not None for r in rows),
        tolerance_ms=tolerance_ms,
        duration_between_rgb_pts_s=rows[-1]["relative_s"],
        source_out_of_order=dict(rgb=rgb_ooo, depth=depth_ooo, mocap=pose_ooo),
        first_rgb_size=rgb_size,
        first_matched_depth=depth_info,
        source=URL,
        license="CC BY 4.0",
    )
    content = b"".join(
        (json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows
    )
    atomic_bytes(root / "work/tum-sensors.jsonl", content)
    atomic_bytes(
        root / "reports/corpus-tum.json", (json.dumps(report, indent=2) + "\n").encode()
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--tolerance-ms", type=int, default=20)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    checksum = config_at(root, CONFIG)["sha256"]
    archive = root / "work/raw/pioneer_360.tgz"
    fetch(archive, URL, checksum)
    base = unpack(root, archive)
    print(json.dumps(register(root, base, checksum, args.tolerance_ms), indent=2))


if __name__ == "__main__":
    main()
