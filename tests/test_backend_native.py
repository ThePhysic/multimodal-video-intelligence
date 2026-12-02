"""Run the Linux native/GPU integration cases with P3_NATIVE_TESTS=1 after the native build."""
import concurrent.futures
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from p3.backends import OnnxBackend, TensorRTBackend


@pytest.fixture
def reference(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("clips", TensorProto.FLOAT, ["batch", 8, 64, 64])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])
    weights = np.arange(24, dtype=np.float32).reshape(8, 3) / 24.0
    graph = helper.make_graph([
        helper.make_node("ReduceMean", ["clips"], ["gray"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["gray", "weights"], ["logits"]),
    ], "native-contract", [x], [y], [numpy_helper.from_array(weights, "weights")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    rgb = np.random.default_rng(147).integers(0, 256, (2, 8, 64, 64, 3), dtype=np.uint8)
    clips = rgb.sum(axis=-1, dtype=np.float32) / 765
    expected = clips.mean(axis=(2, 3)) @ weights
    return path, rgb, clips, expected


def test_onnx_cpu_reference(reference):
    pytest.importorskip("onnxruntime")
    path, _, clips, expected = reference
    np.testing.assert_allclose(OnnxBackend(path).predict(clips), expected, atol=1e-6)


def test_onnx_rejects_fixed_batch_interface(reference):
    pytest.importorskip("onnxruntime")
    import onnx

    path, _, _, _ = reference
    model = onnx.load(path)
    for value in (model.graph.input[0], model.graph.output[0]):
        value.type.tensor_type.shape.dim[0].dim_value = 1
    onnx.save(model, path)
    with pytest.raises(ValueError, match="incompatible ONNX"):
        OnnxBackend(path)


requires_native = pytest.mark.skipif(os.getenv("P3_NATIVE_TESTS") != "1", reason="native build required")


@requires_native
def test_explicit_cuda_device(reference):
    path, _, clips, expected = reference
    np.testing.assert_allclose(OnnxBackend(path, device="cuda:0").predict(clips), expected, atol=1e-6)
    with pytest.raises(ValueError, match="unavailable"):
        OnnxBackend(path, device="cuda:999")


@requires_native
def test_default_cuda_sdk_pins_device_and_excludes_warmup(tmp_path):
    from types import SimpleNamespace
    import torch
    from p3.perception import ARCHITECTURE, CLASSES, SAMPLE_SHAPE, TemporalCNN
    from p3.sdk import Perception

    checkpoint = tmp_path / "test.pt"
    torch.save({"architecture": ARCHITECTURE, "classes": CLASSES,
                "state_dict": TemporalCNN().state_dict()}, checkpoint)
    record = {"version": "fixture", "checkpoint": checkpoint}
    registry = SimpleNamespace(get=lambda _: record, verified=lambda path: path)
    sdk = Perception(registry, device="cuda")
    assert sdk.device.index == torch.cuda.current_device()
    sdk.warmup()
    assert sdk.stats()["processed"] == 0 and sdk.stats()["predictions"] == {}
    frames = np.zeros(SAMPLE_SHAPE, np.uint8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        predictions = list(pool.map(sdk.predict, (frames, frames)))
    assert sdk.stats()["processed"] == 2
    assert sdk.stats()["predictions"] == {predictions[0]["label"]: 2}


@requires_native
def test_resolved_tensor_rt_output_is_checked_before_binding():
    from threading import Lock
    from unittest.mock import Mock
    import torch

    engine = TensorRTBackend.__new__(TensorRTBackend)
    engine.device = torch.cuda.current_device()
    engine.lock = Lock()
    engine.context = Mock()
    engine.context.set_input_shape.return_value = True
    engine.context.get_tensor_shape.return_value = (1, 3)
    batch = torch.zeros((2, 8, 64, 64), device="cuda")
    with pytest.raises(ValueError, match="output shape"):
        engine.run(batch)
    engine.context.set_tensor_address.assert_not_called()


@requires_native
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_client(reference, device):
    path, rgb, _, expected = reference
    raw = path.with_suffix(".rgb")
    rgb[0].tofile(raw)
    client = Path("work/native/build/p3-replay").resolve()
    args = [str(client), str(path), "contract-fixture", device, str(raw), "0.75"]
    values = np.fromstring(subprocess.check_output(args, text=True), sep=" ")
    np.testing.assert_allclose(values[:3], expected[0], atol=1e-6)
    assert values[3] == expected[0].argmax() and values[5] == 0.75
    if device == "cpu":
        subprocess.run([str(client.with_name("p3-check-runtime")), str(path)], check=True)
    raw.write_bytes(b"invalid")
    assert subprocess.run(args, capture_output=True).returncode != 0


@requires_native
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_tensor_rt_reference_and_concurrent_calls(reference, precision, tmp_path):
    path, rgb, clips, expected = reference
    engine = TensorRTBackend(path, precision, tmp_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(engine.predict, [clips[:1], clips[1:]]))
    np.testing.assert_allclose(np.concatenate(results), expected, atol=3e-3)
    np.testing.assert_allclose(engine.predict_rgb(rgb), expected, atol=3e-3)
    np.testing.assert_allclose(TensorRTBackend(path, precision, tmp_path).predict(clips), expected, atol=3e-3)


@requires_native
def test_cache_repairs_valid_plan_from_another_model(reference, tmp_path):
    import onnx
    from onnx import numpy_helper

    path, _, clips, expected = reference
    cache = tmp_path / "engines"
    TensorRTBackend(path, cache_dir=cache)
    (original_entry,) = cache.iterdir()
    other = tmp_path / "other.onnx"
    proto = onnx.load(path)
    weights = proto.graph.initializer[0]
    weights.CopyFrom(numpy_helper.from_array(-numpy_helper.to_array(weights), "weights"))
    onnx.save(proto, other)
    different = TensorRTBackend(other, cache_dir=cache)
    np.testing.assert_allclose(different.predict(clips), -expected, atol=1e-5)
    (other_entry,) = set(cache.iterdir()) - {original_entry}
    wrong = other_entry.read_bytes()
    original_entry.write_bytes(wrong)
    restored = TensorRTBackend(path, cache_dir=cache)
    assert not restored.cache_hit
    np.testing.assert_allclose(restored.predict(clips), expected, atol=1e-5)
    # Damaging only the payload must also miss even if the configuration key is intact.
    good = original_entry.read_bytes()
    original_entry.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    assert not TensorRTBackend(path, cache_dir=cache).cache_hit
    assert TensorRTBackend(path, cache_dir=cache).cache_hit
