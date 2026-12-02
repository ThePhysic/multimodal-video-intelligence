"""Encode an aligned indoor robot session for timestamp-preserving replay."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image

from .artifacts import file_digest, scoped, write_json


def encode(root: Path):
    manifest = root / "work/tum-sensors.jsonl"
    content = manifest.read_bytes()
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty robot session")
    target = root / "work/robot-replay.mkv"
    with TemporaryDirectory(dir=target.parent) as directory:
        temp = Path(directory) / "robot-replay.mkv"
        timestamps, error = _encode_video(root, rows, temp)
        video_sha = file_digest(temp)
        artifact = target.parent / "robot-replays" / (video_sha + ".mkv")
        result = {
            "source_manifest_sha256": hashlib.sha256(content).hexdigest(),
            "video_sha256": video_sha,
            "video_path": artifact.relative_to(root).as_posix(),
            "frames": len(rows),
            "duration_between_frame_pts_s": timestamps[-1] - timestamps[0],
            "max_timestamp_error_s": error,
            "codec": "libx264, yuv420p, CRF 19; timestamps rounded to milliseconds",
            "purpose": "resource and timing measurement on a robot recording; no ground-truth KTH actions",
        }
        # Serialize the two publications across processes, including on Windows.
        with closing(sqlite3.connect(target.with_suffix(".lock.sqlite"))) as lock:
            lock.execute("BEGIN IMMEDIATE")
            # The report always references a completed generation, including if a
            # writer stops between replacing the convenience path and the report.
            artifact.parent.mkdir(exist_ok=True)
            if not artifact.exists():
                os.link(temp, artifact)
            elif file_digest(artifact) != video_sha:
                raise ValueError(f"robot video artifact content changed: {artifact}")
            temp.replace(target)
            write_json(root / "reports/deployment/robot-replay.json", result)
            lock.commit()
    return result


def _encode_video(root, rows, temp):
    previous_pts = None
    with av.open(str(temp), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"preset": "veryfast", "crf": "19", "bf": "0"}
        for index, row in enumerate(rows):
            with Image.open(scoped(root, row["rgb_path"])) as image:
                if index == 0:
                    stream.width, stream.height = image.size
                    stream.pix_fmt = "yuv420p"
                frame = av.VideoFrame.from_image(image.convert("RGB"))
            frame.pts = round(1000 * row["relative_s"])
            if previous_pts is not None and frame.pts <= previous_pts:
                raise ValueError("robot frame timestamps must increase at millisecond resolution")
            previous_pts = frame.pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(temp)) as container:
        timestamps = [float(f.pts * f.time_base) for f in container.decode(video=0)]
    if len(timestamps) != len(rows):
        raise RuntimeError("transcode lost frames")
    error = max(abs(t - r["relative_s"]) for t, r in zip(timestamps, rows, strict=True))
    if error > 0.00051:
        raise RuntimeError(f"timestamp round-trip error {error}s")
    return timestamps, error


if __name__ == "__main__":
    print(encode(Path.cwd()))
