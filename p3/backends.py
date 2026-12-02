"""Execution backends for the temporal classifier's versioned ONNX interface."""
from __future__ import annotations

import hashlib
import json
import platform
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from .artifacts import atomic_bytes


def cuda_gpu_uuid():
    """Map the current logical CUDA device to the physical UUID used by NVIDIA telemetry."""
    import torch

    return "GPU-" + str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)


@lru_cache(maxsize=1)
def _trt_logger():
    # TensorRT shares a process-wide logger across its builders and runtimes.
    import tensorrt as trt
    return trt.Logger(trt.Logger.WARNING)


def _check_numpy(value):
    if not isinstance(value, np.ndarray) or value.dtype != np.float32:
        raise ValueError("expected a float32 numpy batch")
    if value.ndim != 4 or value.shape[1:] != (8, 64, 64) or not value.shape[0]:
        raise ValueError("expected a nonempty N,8,64,64 batch")
    if not np.isfinite(value).all():
        raise ValueError("nonfinite input")
    return np.ascontiguousarray(value)


class OnnxBackend:
    def __init__(self, path, device="cpu"):
        import onnxruntime as ort

        device = str(device)
        cuda = device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit())
        if device != "cpu" and not cuda:
            raise ValueError("expected cpu, cuda, or cuda:<index>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"missing provider {provider}")
        if cuda:
            import torch  # Initialize matching CUDA runtime libraries before ORT.

            torch.cuda.init()
            index = torch.cuda.current_device() if device == "cuda" else int(device[5:])
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {index} is unavailable")
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [(provider, {"use_tf32": "0", "device_id": str(index)})] if cuda else [provider]
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"failed to activate {provider}")
        self.session.disable_fallback()
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != "clips" or
                outputs[0].name != "logits" or inputs[0].type != "tensor(float)" or
                outputs[0].type != "tensor(float)" or inputs[0].shape[1:] != [8, 64, 64] or
                outputs[0].shape[1:] != [3] or isinstance(inputs[0].shape[0], int) or
                isinstance(outputs[0].shape[0], int)):
            raise ValueError("incompatible ONNX interface")
        self.device = device

    def predict(self, clips):
        return self.session.run(["logits"], {"clips": _check_numpy(clips)})[0]


class TensorRTBackend:
    max_batch = 32

    def __init__(self, path, precision="fp32", cache_dir=None):
        import onnx
        import tensorrt as trt
        import torch

        if precision not in {"fp32", "fp16"}:
            raise ValueError("precision must be fp32 or fp16")
        blob = Path(path).read_bytes()
        proto = onnx.load_from_string(blob)
        if any(onnx.external_data_helper.uses_external_data(t) for t in proto.graph.initializer):
            raise ValueError("expected a self-contained ONNX export")
        self.device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(self.device)
        onnx_digest = hashlib.sha256(blob).hexdigest()
        system = platform.uname()
        self.configuration = dict(onnx_sha256=onnx_digest, trt=trt.__version__, gpu=props.name,
                                  cuda=torch.version.cuda, capability=[props.major, props.minor],
                                  precision=precision, max_batch=self.max_batch, tf32=False,
                                  engine_schema=1,
                                  platform=[system.system, system.release, system.machine])
        local_key = {**self.configuration, "gpu_uuid": str(props.uuid)}
        key = hashlib.sha256(json.dumps(local_key, sort_keys=True).encode()).hexdigest()
        # Store the configuration key, digest and raw plan together so an interrupted
        # or concurrent build cannot pair a plan with another builder's metadata.
        target = Path(cache_dir) / (key + ".p3plan") if cache_dir is not None else None
        self.logger = _trt_logger()
        self.runtime = trt.Runtime(self.logger)
        self.engine = None
        self.cache_hit = False
        if target is not None and target.is_file():
            with target.open("rb") as stream:
                stored_key = stream.read(64)
                stored_digest = stream.read(64)
                loaded = stream.read()
            digest = hashlib.sha256(loaded).hexdigest()
            if stored_key == key.encode("ascii") and stored_digest == digest.encode("ascii"):
                self.engine = self.runtime.deserialize_cuda_engine(loaded)
                if self.engine is not None:
                    self.plan_sha256 = digest
                    self.cache_hit = True
        if self.engine is None:
            builder = trt.Builder(self.logger)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse(blob):
                raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
            if network.num_inputs != 1 or network.num_outputs != 1:
                raise ValueError("expected one input and one output")
            inp, out = network.get_input(0), network.get_output(0)
            if (inp.name != "clips" or tuple(inp.shape) != (-1, 8, 64, 64) or
                    out.name != "logits" or tuple(out.shape) != (-1, 3)
                    or inp.dtype != trt.float32 or out.dtype != trt.float32):
                raise ValueError("incompatible dynamic ONNX interface")
            profile = builder.create_optimization_profile()
            profile.set_shape("clips", (1, 8, 64, 64), (8, 8, 64, 64), (self.max_batch, 8, 64, 64))
            config = builder.create_builder_config()
            config.add_optimization_profile(profile)
            config.clear_flag(trt.BuilderFlag.TF32)
            if precision == "fp16":
                config.set_flag(trt.BuilderFlag.FP16)
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError("TensorRT engine build failed")
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError("TensorRT engine initialization failed")
            self.plan_sha256 = hashlib.sha256(bytes(plan)).hexdigest()
            if target is not None:
                header = (key + self.plan_sha256).encode("ascii")
                atomic_bytes(target, header + bytes(plan))
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT context creation failed")
        self.stream = torch.cuda.Stream(device=self.device)
        self.lock = Lock()

    def run(self, tensor):
        """Consume the caller's CUDA stream on a private execution stream."""
        import torch

        if (tensor.dtype != torch.float32 or not tensor.is_cuda or tensor.device.index != self.device
                or not tensor.is_contiguous() or tuple(tensor.shape[1:]) != (8, 64, 64)
                or not 1 <= tensor.shape[0] <= self.max_batch):
            raise ValueError("expected contiguous float32 CUDA clips within engine profile")
        with self.lock, torch.cuda.device(self.device):
            if not self.context.set_input_shape("clips", tuple(tensor.shape)):
                raise RuntimeError("TensorRT rejected shape")
            if tuple(self.context.get_tensor_shape("logits")) != (len(tensor), 3):
                raise ValueError("TensorRT output shape does not match the requested batch")
            output = torch.empty((len(tensor), 3), device=tensor.device, dtype=tensor.dtype)
            if not (self.context.set_tensor_address("clips", tensor.data_ptr()) and
                    self.context.set_tensor_address("logits", output.data_ptr())):
                raise RuntimeError("TensorRT binding failed")
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT enqueue failed")
            # Upon return the host can reuse its input or hand its output to any stream.
            self.stream.synchronize()
            return output

    def predict(self, clips):
        import torch

        x = torch.from_numpy(_check_numpy(clips)).to(f"cuda:{self.device}")
        return self.run(x).cpu().numpy()

    def predict_rgb(self, clips):
        """Execute the complete host RGB to host logits path with fused CUDA preprocessing."""
        import torch
        from .backends_cuda import preprocess

        if (not isinstance(clips, np.ndarray) or clips.dtype != np.uint8 or clips.ndim != 5
                or tuple(clips.shape[1:]) != (8, 64, 64, 3) or not 1 <= len(clips) <= self.max_batch):
            raise ValueError("expected 1..32 packed uint8 RGB clips")
        rgb = torch.from_numpy(np.ascontiguousarray(clips)).to(f"cuda:{self.device}")
        return self.run(preprocess(rgb)).cpu().numpy()
