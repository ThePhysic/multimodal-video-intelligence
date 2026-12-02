"""Measure a sustained stream on the current registered GPU deployment."""

import argparse
from itertools import pairwise
import json
import resource
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

from .artifacts import file_digest, write_json
from .backends import cuda_gpu_uuid
from .registry import Registry
from .sdk import Perception
from .stream import replay


def run(root, source, backend="torch", precision="fp32"):
    reg = Registry(root / "work/registry")
    sdk = Perception(reg, backend=backend, device="cuda", precision=precision)
    sdk.warmup()
    torch.cuda.reset_peak_memory_stats()
    log = root / "work/streams" / (uuid.uuid4().hex + ".jsonl")
    executable = shutil.which("nvidia-smi")
    gpu_uuid = cuda_gpu_uuid()
    samples, sampling_errors = [], []
    stop = threading.Event()
    measured_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()

    def monitor():
        fields = [
            "power.draw",
            "utilization.gpu",
            "temperature.gpu",
            "clocks.sm",
            "memory.used",
        ]
        while not stop.is_set():
            try:
                result = subprocess.run(
                    [
                        executable,
                        "-i",
                        gpu_uuid,
                        "--query-gpu=" + ",".join(fields),
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=True,
                )
                values = []
                for item in result.stdout.strip().split(","):
                    try:
                        values.append(float(item.strip()))
                    except ValueError:
                        values.append(None)
                if len(values) == len(fields):
                    samples.append(
                        {
                            "seconds": time.monotonic() - start,
                            **dict(zip(fields, values)),
                        }
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                sampling_errors.append(str(exc))
                break
            stop.wait(0.4)

    thread = threading.Thread(target=monitor, daemon=True) if executable else None
    cpu = time.process_time()
    if thread:
        thread.start()
    try:
        result = replay(sdk, source, log)
    finally:
        stop.set()
        if thread:
            thread.join()
    elapsed_cpu = time.process_time() - cpu
    power = [s for s in samples if s["power.draw"] is not None]
    # Integrate only between actual readings. No extrapolation to unobserved ends.
    joules = (
        sum(
            (a["power.draw"] + b["power.draw"]) / 2 * (b["seconds"] - a["seconds"])
            for a, b in pairwise(power)
        )
        if len(power) >= 2
        else None
    )
    coverage = power[-1]["seconds"] - power[0]["seconds"] if len(power) >= 2 else 0.0
    report = {
        "measured_utc": measured_utc,
        "stream": result,
        "predictions_sha256": file_digest(log),
        "cpu_process_seconds": elapsed_cpu,
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "telemetry": {
            "device": torch.cuda.get_device_name(),
            "device_selection": "nvidia-smi matched by current CUDA device UUID",
            "samples": samples,
            "sampling_errors": sampling_errors,
            "integrated_gpu_j": joules,
            "power_sample_coverage_seconds": coverage,
            "gpu_j_per_prediction_estimate": (
                joules / coverage / result["prediction_hz"]
            )
            if joules is not None and coverage and result["prediction_hz"]
            else None,
            "boundary": "NVIDIA GPU telemetry, includes other GPU activity; no idle subtraction or whole-device measurement",
        },
        "source": source.name,
        "deployment": sdk.record,
        "runtime": sdk.configuration,
        "edge_hardware": "Physical embedded device unvalidated.",
    }
    write_json(
        root / "reports/deployment" / f"stream-{backend}-{precision}.json", report
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--backend", default="torch")
    parser.add_argument("--precision", default="fp32")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path.cwd(), args.source, args.backend, args.precision)["stream"],
            indent=2,
        )
    )
