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


requires_native = pytest.mark.skipif(os.getenv("P3_NATIVE_TESTS") != "1", reason="native build required")


@requires_native
def test_explicit_cuda_device(reference):
    path, _, clips, expected = reference
    np.testing.assert_allclose(OnnxBackend(path, device="cuda:0").predict(clips), expected, atol=1e-6)
    with pytest.raises(ValueError, match="unavailable"):
        OnnxBackend(path, device="cuda:999")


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
