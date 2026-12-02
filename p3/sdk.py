"""Python SDK for pinned deployments, decoded RGB windows and image sequences."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch

from .perception import CLASSES, SAMPLE_SHAPE, load_model, preprocess


class Perception:
    def __init__(self, registry, *, version=None, backend="torch", device="cpu", precision="fp32"):
        self.record = registry.get(version)
        self.backend, self.device, self.precision = backend, torch.device(device), precision
        if backend == "torch":
            if precision != "fp32":
                raise ValueError("torch SDK path uses fp32")
            self.model = load_model(registry.verified(self.record["checkpoint"]), self.device)
        elif backend in ("onnx", "tensorrt"):
            from .backends import OnnxBackend, TensorRTBackend
            if "onnx" not in self.record:
                raise ValueError("deployment lacks a validated ONNX export")
            artifact = registry.verified(self.record["onnx"])
            if backend == "onnx":
                if precision != "fp32":
                    raise ValueError("this ONNX artifact uses fp32")
                self.model = OnnxBackend(artifact, device=device)
            else:
                if self.device.type != "cuda":
                    raise ValueError("TensorRT requires cuda")
                self.model = TensorRTBackend(artifact, precision=precision, cache_dir=registry.path / "engines")
        else:
            raise ValueError(f"unsupported backend: {backend}")
        self.processed = 0
        self.labels = Counter()

    @torch.inference_mode()
    def predict_batch(self, rgb):
        array = np.asarray(rgb)
        if array.dtype != np.uint8 or array.shape[1:] != SAMPLE_SHAPE or len(array) == 0:
            raise ValueError("expected a nonempty batch of eight 64x64 RGB uint8 frames per clip")
        start = time.perf_counter()
        pixels = torch.from_numpy(np.ascontiguousarray(array))
        if self.backend == "torch":
            logits = self.model(preprocess(pixels.to(self.device))).cpu()
        else:
            logits = torch.from_numpy(self.model.predict(preprocess(pixels).numpy()))
        if logits.shape != (len(array), len(CLASSES)) or not torch.isfinite(logits).all():
            raise RuntimeError("backend returned invalid logits")
        probs = logits.softmax(1).numpy()
        elapsed = (time.perf_counter() - start) * 1000
        results = []
        for probability in probs:
            index = int(probability.argmax())
            label = CLASSES[index]
            results.append({"model_version": self.record["version"], "backend": self.backend,
                            "precision": self.precision, "label": label, "confidence": float(probability[index]),
                            "probabilities": probability.tolist(), "batch_latency_ms": elapsed})
            self.labels[label] += 1
        self.processed += len(array)
        return results

    def predict(self, frames):
        return self.predict_batch(np.asarray(frames)[None])[0]

    def stats(self):
        return {"model_version": self.record["version"], "processed": self.processed,
                "predictions": dict(self.labels)}
