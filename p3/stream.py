"""Paced video replay with a bounded latest-window queue and per-observation timing."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from pathlib import Path

import av
import numpy as np

from .artifacts import file_digest, write_json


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
    if (
        window < 8
        or hop < 1
        or capacity < 1
        or deadline_ms <= 0
        or (max_frames is not None and max_frames < 1)
    ):
        raise ValueError("invalid streaming configuration")
    source_sha = file_digest(source)
    frames = queue.Queue(maxsize=capacity)
    stop, done = threading.Event(), threading.Event()
    errors = []
    counters = {
        "decoded_frames": 0,
        "submitted_windows": 0,
        "dropped_windows": 0,
        "max_queue": 0,
    }
    indices = np.linspace(0, window - 1, 8).round().astype(int)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = log_path.with_suffix(".summary.json")
    if summary_path.exists():
        raise FileExistsError(f"stream result already published: {summary_path}")
    start = time.perf_counter()

    def produce():
        try:
            history = deque(maxlen=window)
            with av.open(str(source)) as media:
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
                        while True:
                            try:
                                frames.put_nowait(packet)
                                break
                            except queue.Full:
                                try:
                                    frames.get_nowait()
                                    counters["dropped_windows"] += 1
                                except queue.Empty:
                                    continue
                        counters["submitted_windows"] += 1
                        counters["max_queue"] = max(
                            counters["max_queue"], frames.qsize()
                        )
                    if max_frames and index + 1 >= max_frames:
                        break
        except Exception as exc:  # noqa: BLE001 -- propagate decoder thread errors to the caller.
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=produce, daemon=True)
    count = misses = 0
    # Fixed memory histogram, .1 ms buckets to 10 seconds with an overflow bucket.
    histogram = np.zeros(100_002, dtype=np.int64)
    with log_path.open("x", encoding="utf-8") as log:
        thread.start()
        try:
            while not done.is_set() or not frames.empty():
                try:
                    index, begin, end, due, pixels = frames.get(timeout=0.05)
                except queue.Empty:
                    continue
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
        "source_name": source.name,
        "model_version": sdk.record["version"],
        "backend": sdk.backend,
        "precision": sdk.precision,
        "measurement": "last-frame presentation deadline to output (paced); decode delivery to output (unpaced); window acquisition precedes this boundary",
    }
    write_json(summary_path, result)
    return result
