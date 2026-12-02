"""Build a recording-isolated, content-addressed video corpus using Daft and PyAV.

Run from the checkout with python -m p3.corpus --help. All media stays local.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time

import av
import numpy as np

from .data_sources import CONFIG, acquire, atomic_bytes, config_at, digest, recordings
from .artifacts import canonical, scoped


VERSION = "kth-uniform-8-64-rgb-bilinear-v1"


def sample_indices(first: int, last: int) -> list[int]:
    """Convert one-based inclusive publisher intervals into zero-based frame indices."""
    if first < 1 or last < first:
        raise ValueError("Invalid inclusive interval")
    return np.linspace(first - 1, last - 1, 8).round().astype(int).tolist()


def decode(
    root: Path, recording: dict, reuse: bool, *, artifact_root: Path | None = None
) -> dict:
    source = scoped(root, recording["source_path"])
    recording_id = recording["recording_id"]
    if not recording_id or any(ch in recording_id for ch in "/\\:"):
        raise ValueError("recording_id must be a filename component")
    output = artifact_root or root
    begin = time.perf_counter()
    with source.open("rb") as stream:
        return _decode_recording(source, stream, recording, reuse, output, begin)


def _decode_recording(source, stream_bytes, recording, reuse, output, begin):
    # Keep the descriptor across hashing and decoding when acquisition replaces a source.
    sha = hashlib.file_digest(stream_bytes, "sha256").hexdigest()
    hashed = time.perf_counter()
    key = hashlib.sha256(
        canonical([recording, sha, VERSION, av.__version__, np.__version__])
    ).hexdigest()
    directory = Path("work/frames") / key
    record_path = output / directory / "complete.json"
    if reuse and record_path.is_file():
        try:
            cached = json.loads(record_path.read_bytes())
            payload_sha = cached.pop("payload_sha256")
            if (
                hashlib.sha256(canonical(cached)).hexdigest() == payload_sha
                and cached["key"] == key
                and cached["rows"]
                and all(
                    Path(r["frames_path"]).parent == directory
                    and digest(output / r["frames_path"]) == r["frames_sha256"]
                    for r in cached["rows"]
                )
            ):
                return {
                    **cached,
                    "cache_hit": True,
                    "stage_s": {
                        "source_hash": hashed - begin,
                        "cache_verify": time.perf_counter() - hashed,
                    },
                }
        except (OSError, ValueError, KeyError, TypeError):
            pass

    intervals = [((a, b), sample_indices(a, b)) for a, b in recording["ranges"]]
    needed = {i for _, indices in intervals for i in indices}
    samples, times = {}, []
    decode_started = time.perf_counter()
    stream_bytes.seek(0)
    with av.open(stream_bytes) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        codec = stream.codec_context.name
        dimensions = [stream.codec_context.width, stream.codec_context.height]
        last_duration = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                raise ValueError(
                    f"{source.name}: corrupt frame or missing PTS at {index}"
                )
            pts = float(frame.pts * frame.time_base)
            if times and pts <= times[-1]:
                raise ValueError(
                    f"{source.name}: non-increasing presentation time at {index}"
                )
            times.append(pts)
            last_duration = (
                float(frame.duration * frame.time_base) if frame.duration else None
            )
            if index in needed:
                samples[index] = frame.reformat(
                    width=64, height=64, format="rgb24", interpolation="BILINEAR"
                ).to_ndarray()
        if not times:
            raise ValueError(f"{source.name}: empty video")
        if not last_duration and len(times) < 2:
            raise ValueError(f"{source.name}: no duration for the last frame")
        stop = times[-1] + (last_duration or (times[-1] - times[-2]))

    decoded = time.perf_counter()
    rows, exclusions = [], []
    for (first, last), indices in intervals:
        if last > len(times):
            exclusions.append(
                {
                    "reason": "publisher_range_exceeds_decoded_frames",
                    "range": [first, last],
                }
            )
            continue
        clip_id = f"{recording['recording_id']}_{first:04}_{last:04}"
        relpath = directory / (clip_id + ".npy")
        buf = io.BytesIO()
        np.save(buf, np.stack([samples[i] for i in indices]), allow_pickle=False)
        content = buf.getvalue()
        atomic_bytes(output / relpath, content)
        rows.append(
            {
                **{k: v for k, v in recording.items() if k != "ranges"},
                "clip_id": clip_id,
                "start_s": times[first - 1],
                "end_s": times[last] if last < len(times) else stop,
                "frame_range": [first, last],
                "sample_indices": indices,
                "sample_times_s": [times[i] for i in indices],
                "source_sha256": sha,
                "frames_path": relpath.as_posix(),
                "frames_sha256": hashlib.sha256(content).hexdigest(),
                "label_origin": "KTH publisher",
                "transform": VERSION,
            }
        )
    result = dict(
        key=key,
        rows=rows,
        exclusions=exclusions,
        frames=len(times),
        duration_s=stop - times[0],
        source_sha256=sha,
        recording_id=recording["recording_id"],
        codec=codec,
        dimensions=dimensions,
    )
    atomic_bytes(
        record_path,
        canonical(
            {**result, "payload_sha256": hashlib.sha256(canonical(result)).hexdigest()}
        ),
    )
    return {
        **result,
        "cache_hit": False,
        "stage_s": {
            "source_hash": hashed - begin,
            "decode_and_resize": decoded - decode_started,
            "materialize": time.perf_counter() - decoded,
        },
    }


def build(
    root: Path,
    items: list[dict],
    workers: int,
    mode: str,
    reuse: bool,
    *,
    artifact_root: Path | None = None,
) -> tuple[list, dict]:
    import daft
    import pyarrow as pa

    if workers < 1 or not items:
        raise ValueError(
            "A non-empty recording set and positive worker count are required"
        )
    started = time.perf_counter()

    def measured(recording):
        begin = time.monotonic_ns()
        cpu = time.process_time()
        result = decode(root, recording, reuse, artifact_root=artifact_root)
        return {
            **result,
            "pid": os.getpid(),
            "start_ns": begin,
            "stop_ns": time.monotonic_ns(),
            "cpu_seconds": time.process_time() - cpu,
        }

    if mode == "serial":
        results = [measured(r) for r in items]
    elif mode == "daft":

        @daft.cls(cpus=1, use_process=True, max_concurrency=workers, max_retries=1)
        class Decoder:
            @daft.method(return_dtype=daft.DataType.string())
            def materialize(self, serialized: str) -> str:
                return canonical(measured(json.loads(serialized))).decode()

        # Supply real Arrow partitions to the local runner. Each actor owns one
        # decoder and returns only metadata to the coordinator.
        parts = min(len(items), workers * 4)
        frame = daft.from_arrow(
            [
                pa.table(
                    {"recording": [canonical(x).decode() for x in items[i::parts]]}
                )
                for i in range(parts)
            ]
        )
        summaries = frame.select(
            Decoder().materialize(daft.col("recording")).alias("summary")
        ).to_pylist()
        results = [json.loads(row["summary"]) for row in summaries]
    else:
        raise ValueError(f"Unknown decode mode: {mode}")
    rows = sorted(
        (row for result in results for row in result["rows"]),
        key=lambda r: r["clip_id"],
    )
    if not rows or len({x["clip_id"] for x in rows}) != len(rows):
        raise ValueError("Empty corpus or duplicate clip IDs")
    for identity in ("subject", "recording_id", "source_sha256", "frames_sha256"):
        owners = {}
        for row in rows:
            if owners.setdefault(row[identity], row["split"]) != row["split"]:
                raise ValueError(f"Split leakage through {identity}: {row[identity]}")
    elapsed = time.perf_counter() - started
    duration = sum(x["duration_s"] for x in results)
    excluded = [
        {**exc, "recording_id": x["recording_id"]}
        for x in results
        for exc in x["exclusions"]
    ]
    events = sorted(
        [(x["start_ns"], 1) for x in results] + [(x["stop_ns"], -1) for x in results]
    )
    active = peak_active = 0
    for _, change in events:
        active += change
        peak_active = max(active, peak_active)
    stages = Counter()
    for result in results:
        stages.update(result["stage_s"])
    stats = dict(
        mode=mode,
        workers=workers if mode == "daft" else 1,
        worker_processes=len({x["pid"] for x in results}),
        peak_simultaneous_records=peak_active,
        summed_record_worker_wall_s=dict(stages),
        summed_record_cpu_s=sum(x["cpu_seconds"] for x in results),
        cache_hits=sum(x["cache_hit"] for x in results),
        recordings=len(items),
        clips=len(rows),
        wall_seconds=elapsed,
        video_hours=duration / 3600,
        video_hours_per_wall_hour=duration / elapsed,
        source_frames=sum(x["frames"] for x in results),
        exclusions=excluded,
        split_counts=dict(Counter(r["split"] for r in rows)),
        clip_rows_sha256=hashlib.sha256(
            b"".join(canonical(r) + b"\n" for r in rows)
        ).hexdigest(),
    )
    return rows, stats


def publish(root: Path, rows: list, stats: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    # Atomic replacement is the visibility boundary. A crash leaves the prior manifest readable.
    content = b"".join(canonical(row) + b"\n" for row in rows)
    version = hashlib.sha256(content).hexdigest()
    atomic_bytes(root / "work" / "manifests" / f"{version}.jsonl", content)
    columnar = pa.BufferOutputStream()
    parquet.write_table(pa.Table.from_pylist(rows), columnar, compression="zstd")
    atomic_bytes(
        root / "work" / "manifests" / f"{version}.parquet",
        columnar.getvalue().to_pybytes(),
    )
    atomic_bytes(root / "work" / "corpus-run.json", canonical(stats))
    atomic_bytes(root / "work" / "clips.jsonl", content)


def check_sources(root: Path, rows: list) -> None:
    source_hashes = {r["source_path"]: r["source_sha256"] for r in rows}
    expected = config_at(root, CONFIG)["source_register_sha256"]
    if hashlib.sha256(canonical(source_hashes)).hexdigest() != expected:
        raise ValueError(
            "KTH source bytes or recording membership differ from the verified release"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["acquire", "build", "benchmark"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "acquire":
        return acquire(root)
    items = recordings(root)
    if args.command == "build":
        rows, stats = build(root, items, args.workers, "daft", True)
        check_sources(root, rows)
        publish(root, rows, stats)
        print(json.dumps(stats, indent=2))
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    import daft

    # Matched recordings, decoder, frame sampling, serialization and destination.
    # Alternate order across repeats for OS page cache, without claiming cold storage.
    runs, fingerprints = [], set()
    scratch = root / "work" / "corpus-benchmark"
    for repetition in range(args.repeats):
        order = ["serial", "daft"] if repetition % 2 == 0 else ["daft", "serial"]
        for mode in order:
            rows, stats = build(
                root, items, args.workers, mode, False, artifact_root=scratch
            )
            check_sources(root, rows)
            fingerprints.add(stats["clip_rows_sha256"])
            runs.append(stats)
    if len(fingerprints) != 1:
        raise ValueError("Serial and parallel outputs differ")
    resumed, resume_stats = build(
        root, items, args.workers, "daft", True, artifact_root=scratch
    )
    check_sources(root, resumed)
    if (
        resume_stats["cache_hits"] != len(items)
        or resume_stats["clip_rows_sha256"] not in fingerprints
    ):
        raise ValueError("Resumed computation differs from the full decode")
    report = dict(
        runs=runs,
        warm_recovery=resume_stats,
        daft=daft.__version__,
        pyav=av.__version__,
        numpy=np.__version__,
        platform=platform.platform(),
        python=platform.python_version(),
        measurement="source hashing through decode, NPY/cache-record writes and row collection; excludes download, extraction and final manifest publication",
    )
    atomic_bytes(
        root / "reports/corpus-benchmark.json",
        json.dumps(report, indent=2).encode() + b"\n",
    )


if __name__ == "__main__":
    main()
