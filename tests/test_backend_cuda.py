import pytest

from p3.backends_cuda import preprocess

torch = pytest.importorskip("torch")
pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU integration")


@pytest.mark.parametrize("shape", [(1, 1, 1, 1, 3), (2, 3, 17, 5, 3), (7, 8, 64, 64, 3)])
@pytest.mark.parametrize("variant", ["scalar", "four"])
def test_normalization_matches_reference(shape, variant):
    x = torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)
    ref = x.float().sum(-1).div(765)
    torch.testing.assert_close(preprocess(x, variant), ref, rtol=0, atol=1e-7)


def test_unaligned_and_non_default_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(22, dtype=torch.uint8, device="cuda")[1:].reshape(1, 1, 7, 1, 3)
        y = preprocess(x)
        torch.testing.assert_close(y, x.float().sum(-1) / 765, rtol=0, atol=1e-7)


@pytest.mark.parametrize("kind", ["empty", "stride", "channels", "host", "dtype"])
def test_invalid_cuda_inputs(kind):
    x = torch.zeros((1, 2, 4, 4, 3), dtype=torch.uint8, device="cuda")
    invalid = {"empty": x[:0], "stride": x[:, :, :, ::2], "channels": x[..., :2],
               "host": x.cpu(), "dtype": x.float()}[kind]
    with pytest.raises(ValueError):
        preprocess(invalid)


@pytest.mark.parametrize("variant,width", [("scalar", 1), ("four", 4)])
def test_device_guard_regions(variant, width):
    import cupy as cp
    import numpy as np
    from p3.backends_cuda import _kernel

    kernel = _kernel("gray_"+variant, cp.cuda.Device().id)
    for n in (1, 3, 4, 5, 255, 256, 257, 1023, 1024, 1025):
        rgb = cp.arange(3*n+32, dtype=cp.uint8)
        out = cp.full(n+8, -77.0, dtype=cp.float32)
        kernel(((n+256*width-1)//(256*width),), (256,),
               (np.uint64(rgb.data.ptr+16), np.uint64(out.data.ptr+16), np.uint64(n)))
        actual = out.get()
        np.testing.assert_array_equal(actual[:4], -77)
        np.testing.assert_array_equal(actual[-4:], -77)
        expected = rgb.get()[16:16+3*n].reshape(n, 3).sum(-1)/765
        np.testing.assert_allclose(actual[4:-4], expected, rtol=0, atol=1e-7)
