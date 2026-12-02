"""Paced video replay with a bounded latest-window queue and per-observation timing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np

from .artifacts import exclusive_text_output, file_digest, write_json


def _publish(log_path, summary_path, request, staged=None, result=None):
    # Only commit/recovery holds this lock. Decoding and inference can run concurrently.
    state = log_path.parent / ".p3-streams"
    state.mkdir(exist_ok=True)
    pending = state / (hashlib.sha256(os.path.normcase(log_path.name).encode()).hexdigest() + ".json")
    staged_digest = file_digest(staged) if staged is not None else None
    with closing(sqlite3.connect(state / "publication.sqlite")) as lock:
        lock.execute("BEGIN IMMEDIATE")
        if summary_path.exists():
            raise FileExistsError(f"stream result already published: {summary_path}")
        if log_path.exists():
            if not pending.is_file():
                raise FileExistsError(log_path)
            receipt = json.loads(pending.read_bytes())
            if file_digest(log_path) != receipt["log_sha256"]:
                raise ValueError("stream log differs from its pending completion receipt")
            write_json(summary_path, receipt["result"])
            pending.unlink()
            if receipt["request"] != request:
                raise FileExistsError(f"recovered a different stream run: {summary_path}")
            return receipt["result"]
        if staged is None:
            return None
        write_json(pending, {"request": request, "log_sha256": staged_digest, "result": result})
        os.link(staged, log_path)
        write_json(summary_path, result)
        pending.unlink()
    return result


def replay(
    sdk,
    source: Path,
    log_path: Path,
    *,
    window=43,
    hop=1,
    capacity=2,
    deadline_ms=40.0,
    paced=True,
    max_frames=None,
):
    limits = (window, hop, capacity) if max_frames is None else (window, hop, capacity, max_frames)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in limits):
        raise ValueError("invalid streaming configuration")
    window, hop, capacity = int(window), int(hop), int(capacity)
    if (
        window < 8
        or hop < 1
        or capacity < 1
        or not isinstance(deadline_ms, Real)
        or not math.isfinite(deadline_ms)
        or deadline_ms <= 0
        or (max_frames is not None and max_frames < 1)
    ):
        raise ValueError("invalid streaming configuration")
    deadline_ms = float(deadline_ms)
    settings = dict(window=window, hop=hop, capacity=capacity, deadline_ms=deadline_ms,
                    paced=bool(paced), max_frames=None if max_frames is None else int(max_frames))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = (log_path.with_suffix(".summary.json") if log_path.suffix.lower() == ".jsonl"
                    else log_path.with_name(log_path.name + ".stream-summary.json"))
    with source.open("rb") as source_file:
        initial = os.fstat(source_file.fileno())
        source_sha = hashlib.file_digest(source_file, "sha256").hexdigest()
        source_file.seek(0)
        request = dict(settings, source_sha256=source_sha, source_name=source.name,
                       model_version=sdk.record["version"], runtime_id=getattr(sdk, "runtime_id", None),
                       backend=sdk.backend, precision=sdk.precision)
        recovered = _publish(log_path, summary_path, request)
        if recovered is not None:
            return recovered
        with TemporaryDirectory(dir=log_path.parent) as directory:
            staged = Path(directory) / "predictions.jsonl"
            result = _measure(sdk, source_file, source.name, source_sha, staged, **settings)
            final = os.fstat(source_file.fileno())
            if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
                raise ValueError("source video changed during stream processing")
            return _publish(log_path, summary_path, request, staged, result)


def _measure(sdk, source_file, source_name, source_sha, staged, *,
             window, hop, capacity, deadline_ms, paced, max_frames):
    frames = deque()
    available = threading.Condition()
    stop = threading.Event()
    done = False
    errors = []
    counters = {
        "decoded_frames": 0,
        "submitted_windows": 0,
        "dropped_windows": 0,
        "max_queue": 0,
    }
    indices = np.linspace(0, window - 1, 8).round().astype(int)

    def produce():
        nonlocal done
        try:
            history = deque(maxlen=window)
            with av.open(source_file) as media:
                stream = media.streams.video[0]
                stream.codec_context.thread_count = 1
                previous = first_pts = None
                origin = time.perf_counter()
                for index, frame in enumerate(media.decode(stream)):
                    if stop.is_set():
                        break
                    if frame.pts is None or frame.is_corrupt:
                        raise ValueError(f"invalid input frame at {index}")
                    pts = float(frame.pts * frame.time_base)
                    if previous is not None and pts <= previous:
                        raise ValueError("non-increasing presentation timestamp")
                    if first_pts is None:
                        first_pts = pts
                    previous = pts
                    due = origin + pts - first_pts if paced else time.perf_counter()
                    if paced and stop.wait(max(0, due - time.perf_counter())):
                        break
                    pixels = frame.reformat(
                        width=64, height=64, format="rgb24", interpolation="BILINEAR"
                    ).to_ndarray()
                    history.append((pts, pixels))
                    counters["decoded_frames"] += 1
                    if len(history) == window and (index - window + 1) % hop == 0:
                        packet = (
                            index,
                            history[0][0],
                            pts,
                            due,
                            [history[i][1] for i in indices],
                        )
                        with available:
                            if len(frames) == capacity:
                                frames.popleft()
                                counters["dropped_windows"] += 1
                            frames.append(packet)
                            counters["submitted_windows"] += 1
                            counters["max_queue"] = max(counters["max_queue"], len(frames))
                            available.notify()
                    if max_frames and index + 1 >= max_frames:
                        break
                decoded = counters["decoded_frames"]
                if not stop.is_set() and (max_frames is None or decoded < max_frames):
                    if not decoded or (stream.frames and decoded != stream.frames):
                        raise ValueError(f"decoded {decoded} video frames; container declares {stream.frames}")
        except Exception as exc:  # noqa: BLE001 -- propagate decoder thread errors to the caller.
            errors.append(exc)
        finally:
            with available:
                done = True
                available.notify()

    thread = threading.Thread(target=produce, daemon=True)
    count = misses = 0
    # Fixed memory histogram, .1 ms buckets to 10 seconds with an overflow bucket.
    histogram = np.zeros(100_002, dtype=np.int64)
    with exclusive_text_output(staged) as log:
        start = time.perf_counter()
        thread.start()
        try:
            while True:
                with available:
                    available.wait_for(lambda: frames or done)
                    if not frames:
                        break
                    index, begin, end, due, pixels = frames.popleft()
                prediction = sdk.predict(np.stack(pixels))
                latency = (time.perf_counter() - due) * 1000
                count += 1
                misses += int(latency > deadline_ms)
                histogram[min(int(np.ceil(latency * 10)), len(histogram) - 1)] += 1
                log.write(
                    json.dumps(
                        {
                            **prediction,
                            "frame": index,
                            "start_s": begin,
                            "end_s": end,
                            "source_sha256": source_sha,
                            "latency_ms": latency,
                        }
                    )
                    + "\n"
                )
        finally:
            stop.set()
            thread.join()
        if errors:
            raise RuntimeError("stream producer failed") from errors[0]
    runtime = time.perf_counter() - start
    cumulative = histogram.cumsum()

    def quantile(q):
        if not count:
            return None
        idx = int(np.searchsorted(cumulative, int(np.ceil(count * q))))
        return idx / 10 if idx < len(histogram) - 1 else None

    result = {
        **counters,
        "processed_windows": count,
        "wall_seconds": runtime,
        "prediction_hz": count / runtime,
        "deadline_ms": deadline_ms,
        "deadline_misses": misses,
        "window_frames": window,
        "hop_frames": hop,
        "latency_ms": {
            p: quantile(q) for p, q in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]
        },
        "latency_over_10s": int(histogram[-1]),
        "policy": "evict oldest queued window",
        "capacity": capacity,
        "paced_from_source_pts": paced,
        "source_sha256": source_sha,
        "source_name": source_name,
        "model_version": sdk.record["version"],
        "backend": sdk.backend,
        "precision": sdk.precision,
        "measurement": "last-frame presentation deadline to output (paced); decode delivery to output (unpaced); window acquisition precedes this boundary",
    }
    return result
