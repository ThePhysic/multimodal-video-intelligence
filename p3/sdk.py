"""Python SDK for pinned deployments, decoded RGB windows and image sequences."""

from __future__ import annotations

import time
from collections import Counter
from importlib.metadata import version as package_version
from threading import Lock

import numpy as np
import torch

from .artifacts import digest
from .perception import CLASSES, SAMPLE_SHAPE, load_model, preprocess


class Perception:
    def __init__(
        self, registry, *, version=None, backend="torch", device="cpu", precision="fp32"
    ):
        self.record = registry.get(version)
        self.backend, self.device, self.precision = (
            backend,
            torch.device(device),
            precision,
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if backend == "torch":
            if precision != "fp32":
                raise ValueError("torch SDK path uses fp32")
            if self.device.type == "cuda":
                # Match the strict FP32 reference used in the backend study. PyTorch
                # exposes these precision policies at process scope.
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            self.model = load_model(
                registry.verified(self.record["checkpoint"]), self.device
            )
        elif backend in ("onnx", "tensorrt"):
            from .backends import OnnxBackend, TensorRTBackend

            if "onnx" not in self.record:
                raise ValueError("deployment lacks a validated ONNX export")
            artifact = registry.verified(self.record["onnx"])
            if backend == "onnx":
                if precision != "fp32":
                    raise ValueError("this ONNX artifact uses fp32")
                self.model = OnnxBackend(artifact, device=str(self.device))
            else:
                if self.device.type != "cuda":
                    raise ValueError("TensorRT requires cuda")
                with torch.cuda.device(self.device):
                    self.model = TensorRTBackend(
                        artifact,
                        precision=precision,
                        cache_dir=registry.path / "engines",
                    )
        else:
            raise ValueError(f"unsupported backend: {backend}")
        self.configuration = {
            "model_version": self.record["version"],
            "backend": backend,
            "precision": precision,
            "device": str(self.device),
            "torch": str(torch.__version__),
            "preprocessing": "RGB sum / 765",
        }
        if backend == "tensorrt":
            self.configuration.update(
                engine_sha256=self.model.plan_sha256,
                preprocessing="CUDA C++ packed four-pixel RGB sum / 765",
                tensorrt=package_version("tensorrt-cu12"),
            )
        if backend == "onnx":
            import onnxruntime

            self.configuration["onnxruntime"] = onnxruntime.__version__
        self.runtime_id = digest(self.configuration)
        self.processed = 0
        self.labels = Counter()
        self.stats_lock = Lock()

    @torch.inference_mode()
    def _infer_batch(self, rgb):
        array = np.asarray(rgb)
        if (
            array.dtype != np.uint8
            or array.shape[1:] != SAMPLE_SHAPE
            or len(array) == 0
        ):
            raise ValueError(
                "expected a nonempty batch of eight 64x64 RGB uint8 frames per clip"
            )
        start = time.perf_counter()
        pixels = torch.from_numpy(np.ascontiguousarray(array))
        if self.backend == "torch":
            logits = self.model(preprocess(pixels.to(self.device))).cpu()
        elif self.backend == "tensorrt":
            batches = [
                torch.from_numpy(self.model.predict_rgb(chunk.numpy()))
                for chunk in pixels.split(self.model.max_batch)
            ]
            logits = torch.cat(batches, dim=0)
        else:
            logits = torch.from_numpy(self.model.predict(preprocess(pixels).numpy()))
        if (
            logits.shape != (len(array), len(CLASSES))
            or not torch.isfinite(logits).all()
        ):
            raise RuntimeError("backend returned invalid logits")
        probs = logits.softmax(1).numpy()
        elapsed = (time.perf_counter() - start) * 1000
        results = []
        for probability in probs:
            index = int(probability.argmax())
            label = CLASSES[index]
            results.append(
                {
                    "model_version": self.record["version"],
                    "runtime_id": self.runtime_id,
                    "backend": self.backend,
                    "precision": self.precision,
                    "label": label,
                    "confidence": float(probability[index]),
                    "probabilities": probability.tolist(),
                    "batch_latency_ms": elapsed,
                }
            )
        return results

    def warmup(self):
        """Exercise the deployed preprocessing, model and postprocessing paths once."""
        self._infer_batch(np.zeros((1, *SAMPLE_SHAPE), dtype=np.uint8))

    def predict_batch(self, rgb):
        results = self._infer_batch(rgb)
        with self.stats_lock:
            self.labels.update(result["label"] for result in results)
            self.processed += len(results)
        return results

    def predict(self, frames):
        return self.predict_batch(np.asarray(frames)[None])[0]

    def stats(self):
        with self.stats_lock:
            return {
                "model_version": self.record["version"],
                "runtime": dict(self.configuration),
                "runtime_id": self.runtime_id,
                "processed": self.processed,
                "predictions": dict(self.labels),
            }
