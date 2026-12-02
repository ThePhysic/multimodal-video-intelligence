"""Encode an aligned indoor robot session for timestamp-preserving replay."""

from fractions import Fraction
from pathlib import Path

import av
from PIL import Image

from .artifacts import file_digest, read_rows, scoped, write_json


def encode(root: Path):
    manifest = root / "work/tum-sensors.jsonl"
    rows = read_rows(manifest)
    if not rows:
        raise ValueError("empty robot session")
    target = root / "work/robot-replay.mkv"
    temp = target.with_suffix(".partial.mkv")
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
    temp.replace(target)
    result = {
        "source_manifest_sha256": file_digest(manifest),
        "video_sha256": file_digest(target),
        "frames": len(rows),
        "duration_between_frame_pts_s": timestamps[-1] - timestamps[0],
        "max_timestamp_error_s": error,
        "codec": "libx264, yuv420p, CRF 19; timestamps rounded to milliseconds",
        "purpose": "resource and timing measurement on a robot recording; no ground-truth KTH actions",
    }
    write_json(root / "reports/deployment/robot-replay.json", result)
    return result


if __name__ == "__main__":
    print(encode(Path.cwd()))
