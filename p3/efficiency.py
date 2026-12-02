"""Matched data-loader comparison using the frozen seed subjects and development data."""

import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import torch

from .artifacts import digest, read_rows, scoped, write_json
from .curation import check_splits
from .perception import TemporalCNN
from .study import Clips, configure, gold, outputs, sync, train


def run(root: Path, device_name="cuda", repeats=3, epochs=3):
    if any(type(n) is not int or n < 1 for n in (repeats, epochs)):
        raise ValueError("repeats and epochs must be positive integers")
    cfg = json.loads((root / "configs/perception.json").read_text())
    device = torch.device(device_name)
    configure(cfg["training_seed"], device)
    rows = sorted(read_rows(root / "work/clips.jsonl"), key=lambda r: r["clip_id"])
    check_splits(rows)
    seed = [
        r
        for r in rows
        if r["split"] == "train" and r["subject"] in cfg["base_subjects"]
    ]
    if not seed or {r["subject"] for r in seed} != set(cfg["base_subjects"]):
        raise ValueError("missing declared training subjects")
    dev = Clips(root, [r for r in rows if r["split"] == "dev"])
    # Take a byte-verified snapshot on the experiment filesystem before timing.
    # Both loaders then measure the original npy loading operation on the same inputs.
    with tempfile.TemporaryDirectory(dir=root / "work") as temp:
        snapshot = Path(temp)
        frozen = []
        for row in seed:
            pixels = scoped(root, row["frames_path"]).read_bytes()
            sha = hashlib.sha256(pixels).hexdigest()
            if sha != row["frames_sha256"]:
                raise ValueError(f"clip content changed: {row['clip_id']}")
            name = f"{sha}.npy"
            (snapshot / name).write_bytes(pixels)
            frozen.append({**row, "frames_path": name})
        result = _measure(snapshot, frozen, dev, cfg, device, repeats, epochs)
    result["training_rows_sha256"] = digest(seed)
    result["development_rows_sha256"] = digest(dev.rows)
    write_json(root / "reports/perception/training-efficiency.json", result)
    return result


def _measure(snapshot, seed, dev, cfg, device, repeats, epochs):
    samples = len(seed) * epochs
    runs = []
    for rep in range(repeats):
        for cache in [False, True] if rep % 2 == 0 else [True, False]:
            configure(cfg["training_seed"], device)
            model = TemporalCNN().to(device)
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            data = Clips(snapshot, seed, cache=cache, verify_frames=False)
            setup = time.perf_counter() - start
            start = time.perf_counter()
            history = train(model, data, device, cfg, epochs)
            sync(device)
            seconds = time.perf_counter() - start
            peak = (
                torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None
            )
            pred = outputs(model, dev, device)[1].argmax(1)
            runs.append(
                {
                    "repeat": rep,
                    "host_array_cache": cache,
                    "setup_seconds": setup,
                    "optimization_seconds": seconds,
                    "samples_per_second": samples / seconds,
                    "including_setup_samples_per_second": samples / (setup + seconds),
                    "validation_accuracy": float((pred == gold(dev.rows)).mean()),
                    "loss": history,
                    "peak_torch_cuda_allocated_bytes": peak,
                    "resident_rgb_tensor_bytes": data.arrays.numel() if cache else 0,
                }
            )
            del model, data
    return {
        "runs": runs,
        "epochs": epochs,
        "seed": cfg["training_seed"],
        "samples_per_run": samples,
        "batch_size": cfg["batch_size"],
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "scope": "On-demand npy reads versus preloaded uint8 RGB. Source tensors are copied into a SHA-256-verified snapshot on the work filesystem before timing. OS page cache uncontrolled. Setup includes validation of snapshot paths and requested host tensor allocation. Training includes host reads, device transfers, forward, backward, and optimizer.",
        "medians_including_setup_samples_per_second": {
            str(cache): statistics.median(
                r["including_setup_samples_per_second"]
                for r in runs
                if r["host_array_cache"] == cache
            )
            for cache in (False, True)
        },
    }
