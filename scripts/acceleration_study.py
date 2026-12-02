"""Measure the trained checkpoint, its exports, and the fused preprocessing operation."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import av
import numpy as np
import pynvml as nv
import torch

from p3.backends import OnnxBackend, TensorRTBackend, cuda_gpu_uuid
from p3.backends_cuda import _kernel, preprocess as fused
from p3.perception import CLASSES, load_model, preprocess


ROOT = Path(".")
MODELS = ROOT / "work/models"
REPORT = ROOT / "reports/acceleration"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def distribution(values):
    return dict(n=len(values), mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)))


def timed(fn):
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) / 1e6


def trace(name, function, count=12):
    for _ in range(8):
        function()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(count):
            with torch.profiler.record_function(name):
                function()
        torch.cuda.synchronize()
    trace_dir = ROOT / "work/native/traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{name}.json"
    prof.export_chrome_trace(str(path))
    raw = json.loads(path.read_bytes())
    events = [e for e in raw["traceEvents"] if e.get("cat") == "kernel"]
    if not events:
        raise RuntimeError("CUPTI produced no kernel events")
    groups = collections.defaultdict(list)
    for e in events:
        groups[e["name"]].append(e["dur"])
    # Keep operator, CUDA API and kernel event timelines in the release.
    # The raw unabridged trace is regenerated in work/ by this command.
    trimmed = [{k: e[k] for k in ("name", "cat", "ph", "pid", "tid", "ts", "dur") if k in e}
               for e in raw["traceEvents"] if e.get("cat") in {"kernel", "user_annotation",
                       "cuda_runtime", "gpu_memcpy", "cpu_op"}]
    out = REPORT / f"{name}.trace.json.gz"
    with gzip.GzipFile(filename=str(out), mode="wb", mtime=0) as f:
        f.write(json.dumps({"traceEvents": trimmed}, separators=(",", ":")).encode())
    return {"iterations": count, "kernel_us_per_call": sum(e["dur"] for e in events) / count,
            "kernels": [{"name": k, "us": distribution(v)} for k, v in groups.items()]}


def raw_batch(rows):
    return np.stack([np.load(r["frames_path"], allow_pickle=False) for r in rows])


def source_clip(row):
    indices = row["sample_indices"]
    wanted = set(indices)
    found = {}
    with av.open(row["source_path"]) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                found[i] = frame.reformat(width=64, height=64, format="rgb24",
                                          interpolation="BILINEAR").to_ndarray()
            if i == indices[-1]:
                break
    return np.stack([found[i] for i in indices])


def validate(rows, providers):
    labels = np.array([CLASSES.index(row["label"]) for row in rows])
    scores = {name: [] for name in providers}
    for start in range(0, len(rows), 16):
        rgb = raw_batch(rows[start:start+16])
        clips = rgb.sum(axis=-1, dtype=np.float32) / np.float32(765)
        for name, bound in providers.items():
            scores[name].append(bound(clips))
    scores = {k: np.concatenate(v) for k, v in scores.items()}
    baseline = scores["torch-fp32"]
    return {name: {"accuracy": float((x.argmax(1) == labels).mean()),
                   "argmax_agreement_with_torch": float((x.argmax(1) == baseline.argmax(1)).mean()),
                   "decisions_differing_from_torch": [
                       {"clip_id": rows[i]["clip_id"], "actual": rows[i]["label"],
                        "torch": CLASSES[baseline[i].argmax()], "backend": CLASSES[x[i].argmax()]}
                       for i in np.flatnonzero(x.argmax(1) != baseline.argmax(1))],
                   "max_abs_logit_delta": float(np.abs(x - baseline).max()),
                   "mean_abs_logit_delta": float(np.abs(x - baseline).mean()),
                   "test_clips": len(x),
                   "confusion_true_by_pred": np.bincount(labels*3+x.argmax(1), minlength=9).reshape(3,3).tolist()}
            for name, x in scores.items()}


def profile_ops(cached, model):
    info = {}
    for batch in (1, 16):
        x = torch.from_numpy(cached[:batch]).cuda()
        torch.cuda.synchronize()
        traces = {}
        for name, fn in [("eager", lambda: preprocess(x)), ("scalar", lambda: fused(x, "scalar")),
                         ("four", lambda: fused(x))]:
            entry = trace(f"batch{batch}-{name}", fn)
            if name != "eager":
                attrs = _kernel(f"gray_{name}", x.device.index).attributes
                entry["registers_per_thread"] = attrs["num_regs"]
                entry["static_shared_bytes"] = attrs["shared_size_bytes"]
                entry["block_threads"] = 256
                entry["grid_blocks"] = (x.numel()//3 + (256 if name == "scalar" else 1024)-1) // (
                    256 if name == "scalar" else 1024)
                entry["effective_GB_per_s"] = x.numel() / 3 * 7 / entry["kernel_us_per_call"] / 1000
            traces[name] = entry
        traces["reference_pipeline"] = trace(f"batch{batch}-reference-model", lambda: model(preprocess(x)))
        info[str(batch)] = traces
    return info


def benchmark_apis(cached, providers):
    result = {}
    for batch in (1, 16):
        inputs = cached[:batch].sum(axis=-1, dtype=np.float32) / np.float32(765)
        result[str(batch)] = {}
        for name, forward in providers.items():
            for _ in range(20):
                forward(inputs)
            ms = [timed(lambda: forward(inputs))[1] for _ in range(120)]
            result[str(batch)][name] = {"request_ms": distribution(ms),
                                        "clips_per_s": batch * 1000 / np.mean(ms)}
    return result


def native_replay(rows, model):
    executable = Path("work/native/build/p3-replay")
    rng = np.random.default_rng(329)
    records = []
    version = sha(MODELS / "targeted.onnx")
    for i in rng.choice(len(rows), 3, replace=False):
        row = rows[i]
        rgb = source_clip(row)
        path = ROOT / "work/native" / f"{row['clip_id']}.rgb"
        rgb.tofile(path)
        expected = model(preprocess(torch.from_numpy(rgb[None]).cuda())).cpu().numpy()[0]
        for dev in ("cpu","cuda"):
            cmd = [str(executable), str(MODELS/"targeted.onnx"), version, dev, str(path), str(row["start_s"])]
            values = np.fromstring(subprocess.check_output(cmd, text=True), sep=" ")
            if (values.shape != (7,) or not np.isfinite(values).all()
                    or values[3] != expected.argmax() or not np.isclose(values[5], row["start_s"])):
                raise ValueError("native prediction label, timestamp or result shape differs")
            np.testing.assert_allclose(values[:3], expected, rtol=1e-4, atol=1e-4)
            records.append({"clip_id":row["clip_id"], "device":dev, "model_sha256":version,
                            "observation_s":values[5], "sdk_ms":values[6],
                            "max_abs_delta":float(np.abs(values[:3]-expected).max()),
                            "label":CLASSES[int(values[3])]})
    return records


def pipeline(rows, model, trt):
    rng = np.random.default_rng(31)
    targets = [rows[i] for i in rng.choice(len(rows), 18, replace=False)]
    methods = {"torch-eager": lambda x: model(preprocess(x)),
               "torch-four": lambda x: model(fused(x)),
               "trt-fp16-four": lambda x: trt.run(fused(x))}
    values = {name: [] for name in methods}
    stages = {name: {"decode_resize_ms": [], "transfer_inference_result_ms": []} for name in methods}
    for row in targets:
        rgb = source_clip(row)
        np.testing.assert_array_equal(rgb, np.load(row["frames_path"]))
    for name, fn in methods.items():
        for _ in range(5):
            fn(torch.from_numpy(rgb[None]).cuda()).cpu()
    for _ in range(3):
        for row in targets:
            for name in rng.permutation(list(methods)):
                start = time.perf_counter_ns()
                rgb = source_clip(row)
                decoded = time.perf_counter_ns()
                x = torch.from_numpy(rgb[None]).cuda()
                methods[name](x).softmax(1).cpu().numpy().tolist()
                end = time.perf_counter_ns()
                values[name].append((end-start)/1e6)
                stages[name]["decode_resize_ms"].append((decoded-start)/1e6)
                stages[name]["transfer_inference_result_ms"].append((end-decoded)/1e6)
    by_recording = collections.defaultdict(list)
    for i, row in enumerate(targets):
        by_recording[row["recording_id"]].append(i)
    groups = list(by_recording.values())
    boot = np.random.default_rng(227).integers(len(groups), size=(2000, len(groups)))
    paired = {}
    for name in methods.keys() - {"torch-eager"}:
        differences = (np.array(values[name])-values["torch-eager"]).reshape(3, len(targets)).mean(axis=0)
        # Equal weight per sampled recording. Keep all repeated replays together.
        means = np.array([differences[idx].mean() for idx in groups])
        paired[name] = {"mean_delta_from_eager_ms":float(means.mean()),
                        "paired_recording_bootstrap_95_ms":np.quantile(means[boot].mean(axis=1),
                                                                      [.025,.975]).tolist(),
                        "recordings":len(groups)}
    return {"clips": [r["clip_id"] for r in targets], "replays": 3,
            "request_ms": {k: distribution(v) for k,v in values.items()},
            "paired": paired, "raw_request_ms_repeat_then_clip":values,
            "stages": {k: {s: distribution(samples) for s,samples in v.items()} for k,v in stages.items()}}


def sample(handle):
    return {"t": time.perf_counter(), "board_w": nv.nvmlDeviceGetPowerUsage(handle)/1000,
            "temperature_c": nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
            "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
            "gpu_util_pct": nv.nvmlDeviceGetUtilizationRates(handle).gpu,
            "board_memory_mib": nv.nvmlDeviceGetMemoryInfo(handle).used/2**20}


def preflight():
    path = ROOT / "work/clips.jsonl"
    test = [r for s in path.read_text().splitlines() if (r := json.loads(s))["split"] == "test"]
    rows = [test[i] for i in np.random.default_rng(31).choice(len(test), 18, replace=False)]
    for row in rows:
        np.testing.assert_array_equal(source_clip(row), np.load(row["frames_path"]))
    clips = raw_batch(rows[:2]).sum(axis=-1, dtype=np.float32)/765
    expected = load_model(MODELS / "targeted.pt")(torch.from_numpy(clips)).detach().numpy()
    got = OnnxBackend(MODELS / "targeted.onnx").predict(clips)
    np.testing.assert_allclose(got, expected, atol=0.0001)
    nv.nvmlInit()
    try:
        print(json.dumps({"decoded_windows": len(rows), "test":len(test), "telemetry":sample(
            nv.nvmlDeviceGetHandleByUUID(cuda_gpu_uuid()))}))
    finally:
        nv.nvmlShutdown()


@torch.inference_mode()
def sustained(name, seconds):
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByUUID(cuda_gpu_uuid())
    board_before = sample(handle)["board_memory_mib"]
    manifest = ROOT/"work/clips.jsonl"
    rows = [r for s in manifest.read_text().splitlines() if (r := json.loads(s))["split"] == "test"]
    row = rows[np.random.default_rng(52).choice(len(rows), 16, replace=False)[0]]
    rgb = torch.from_numpy(raw_batch([row]))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if name == "torch-eager":
        model = load_model(MODELS/"targeted.pt", "cuda")
        function = lambda x: model(preprocess(x))
    else:
        engine = TensorRTBackend(MODELS/"targeted.onnx", "fp16", ROOT/"work/engines")
        function = lambda x: engine.run(fused(x))
    try:
        for _ in range(40):
            function(rgb.cuda()).cpu()
        samples = [sample(handle)]
        stop = threading.Event()
        errors = []
        def poll():
            try:
                while not stop.wait(.1):
                    samples.append(sample(handle))
            except nv.NVMLError as exc:
                errors.append(exc)
        worker = threading.Thread(target=poll)
        worker.start()
        latencies = []
        start = time.perf_counter()
        try:
            while time.perf_counter() - start < seconds:
                _, ms = timed(lambda: function(rgb.cuda()).softmax(1).cpu().numpy())
                latencies.append(ms)
        finally:
            end = time.perf_counter()
            stop.set()
            worker.join()
        if errors:
            raise RuntimeError("GPU telemetry sampling failed") from errors[0]
        samples.append(sample(handle))
        ts = np.array([s["t"] for s in samples])
        watts = np.array([s["board_w"] for s in samples])
        inside = (ts > start) & (ts < end)
        # Integrate exactly over inference wall time with interpolated endpoints.
        t = np.r_[start, ts[inside], end]
        energy = np.trapezoid(np.interp(t, ts, watts), t)
        peak = max(s["board_memory_mib"] for s in samples)
        result = {"wall_s": end-start, "clips": len(latencies), "request_ms": distribution(latencies),
                  "joules_per_clip": float(energy/len(latencies)),
                  "mean_board_w": float(energy/(end-start)), "samples": len(samples),
                  "board_memory_before_loading_mib": board_before, "board_memory_peak_sampled_mib": peak,
                  "additional_board_memory_mib": peak-board_before, "clip_id":row["clip_id"],
                  "telemetry": [{**s, "t": s["t"]-start} for s in samples]}
    finally:
        nv.nvmlShutdown()
    return result


@torch.inference_mode()
def main(seconds, sections):
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_path = MODELS / "targeted.onnx"
    manifest = ROOT / "work/clips.jsonl"
    rows = [r for line in manifest.read_text().splitlines() if (r := json.loads(line))["split"] == "test"]
    model = load_model(MODELS / "targeted.pt", "cuda")
    cache = ROOT / "work/engines"
    cold = {}
    providers = {"torch-fp32": lambda x: model(torch.from_numpy(x).cuda()).cpu().numpy()}
    for dev in ("cpu", "cuda"):
        session, ms = timed(lambda: OnnxBackend(model_path, dev))
        providers["ort-"+dev] = session.predict
        cold["ort-"+dev] = ms
    engines = {}
    for precision in ("fp32", "fp16"):
        engine, ms = timed(lambda: TensorRTBackend(model_path, precision, cache))
        engines[precision] = engine
        providers["trt-"+precision] = engine.predict
        cold["trt-"+precision] = ms
    cold["note"] = "session construction wall ms; TensorRT uses its local engine cache when available"
    test_sample = np.random.default_rng(52).choice(len(rows), 16, replace=False)
    cached = raw_batch([rows[i] for i in test_sample])
    if "quality" in sections:
        original = json.loads((REPORT / "backends.json").read_text())["engines"]["fp16"]
        quality_providers = dict(providers)
        with tempfile.TemporaryDirectory() as directory:
            # The original timing study stored raw plans locally. Only admit the one
            # identified by the original published digest and matching build settings.
            if original["configuration"] == engines["fp16"].configuration:
                for path in cache.glob("*.plan"):
                    blob = path.read_bytes()
                    if hashlib.sha256(blob).hexdigest() == original["plan_sha256"]:
                        checked = Path(directory) / (path.stem + ".p3plan")
                        checked.write_bytes((path.stem + original["plan_sha256"]).encode("ascii") + blob)
                        archived = TensorRTBackend(model_path, "fp16", directory)
                        if not archived.cache_hit or archived.plan_sha256 != original["plan_sha256"]:
                            raise ValueError("archived engine has incompatible device or cache identity")
                        quality_providers["trt-fp16-original"] = archived.predict
                        break
            save("backend-quality.json", {
                "measured_utc": datetime.now(timezone.utc).isoformat(),
                "class_order": CLASSES, "quality": validate(rows, quality_providers), "batch": 16,
                "checkpoint_sha256": sha(MODELS / "targeted.pt"), "onnx_sha256": sha(model_path),
                "corpus_sha256": sha(manifest), "gpu": torch.cuda.get_device_name(),
                "original_fp16_plan_sha256": original["plan_sha256"],
                "engines": {k: {"plan_sha256": e.plan_sha256, "configuration": e.configuration}
                            for k, e in engines.items()},
            })
    if "backends" in sections:
        first_input = cached[:1].sum(axis=-1, dtype=np.float32)/np.float32(765)
        first = {name: timed(lambda: infer(first_input))[1] for name,infer in providers.items()}
        reference = validate(rows, providers)
        for name, metrics in reference.items():
            if metrics["max_abs_logit_delta"] > (.1 if name == "trt-fp16" else .001):
                raise RuntimeError(f"{name} exceeded numerical tolerance: {metrics}")
        save("backends.json", {"quality": reference, "class_order": CLASSES, "initialization_ms": cold,
                           "first_host_request_ms": first, "measured_utc":datetime.now(timezone.utc).isoformat(),
                           "request_boundary": "normalized float32 host input through host logits",
                           "benchmark": benchmark_apis(cached, providers), "warmup": 20,
                           "model_sha256": sha(model_path), "checkpoint_sha256": sha(MODELS/"targeted.pt"),
                           "engines": {k: {"plan_sha256": e.plan_sha256, "cache_hit": e.cache_hit,
                                           "configuration": e.configuration} for k,e in engines.items()},
                           "corpus_sha256": sha(manifest), "platform": platform.platform(),
                           "python": sys.version, "gpu": torch.cuda.get_device_name(),
                           "version": {p: importlib.metadata.version(p) for p in
                                       ("torch","onnxruntime-gpu","tensorrt-cu12","cupy-cuda12x","av","numpy")},
                           "driver": subprocess.check_output(["nvidia-smi","-i",cuda_gpu_uuid(),"--query-gpu=driver_version",
                                          "--format=csv,noheader"], text=True).strip()})
    if "kernels" in sections:
        save("kernels.json", profile_ops(cached, model))
    if "pipeline" in sections:
        save("decode-to-result.json", pipeline(rows, model, engines["fp16"]))
    if "native" in sections:
        save("native-replay.json", native_replay(rows, model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=30)
    stages = ["backends", "kernels", "pipeline", "native", "power"]
    parser.add_argument("--sections", nargs="+", choices=[*stages, "quality"], default=stages)
    parser.add_argument("--preflight", action="store_true", help="verify decoder, export, and NVML access")
    parser.add_argument("--measure-resource", choices=["torch-eager", "trt-fp16-four"],
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seconds < 5:
        parser.error("sustained runs require at least 5 seconds per configuration")
    if args.preflight:
        preflight()
    elif args.measure_resource:
        result = sustained(args.measure_resource, args.seconds)
        (ROOT/f"work/native/{args.measure_resource}.json").write_text(json.dumps(result))
    elif "power" in args.sections:
        # Benchmark each deployment in a fresh process to release all CUDA contexts
        # and ORT/TensorRT arenas before observing device memory and power.
        command = [sys.executable, "-m", "scripts.acceleration_study"]
        rest = [s for s in args.sections if s != "power"]
        if rest:
            subprocess.run(command + ["--sections", *rest], check=True)
        results = {}
        for name in ["torch-eager", "trt-fp16-four"]:
            subprocess.run(command + ["--measure-resource", name, "--seconds", str(args.seconds)], check=True)
            results[name] = json.loads((ROOT/f"work/native/{name}.json").read_text())
        save("sustained.json", results)
    else:
        main(args.seconds, args.sections)
