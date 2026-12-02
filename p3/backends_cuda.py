"""Fused preprocessing for the CUDA tensor execution path."""
from functools import lru_cache
from importlib.resources import files

import numpy as np


@lru_cache(maxsize=8)
def _kernel(name, device):
    import cupy as cp

    source = files("p3").joinpath("backends_preprocess.cu")
    with cp.cuda.Device(device):
        return cp.RawKernel(source.read_text(), name, options=("--std=c++14", "-lineinfo"))


def preprocess(rgb, variant="four"):
    """Convert contiguous device RGB uint8 to contiguous normalized float32 on its stream."""
    import cupy as cp
    import torch

    if (not rgb.is_cuda or rgb.dtype != torch.uint8 or not rgb.is_contiguous()
            or rgb.ndim != 5 or rgb.shape[-1] != 3 or rgb.numel() == 0):
        raise ValueError("expected nonempty contiguous device [batch,time,height,width,3] RGB uint8")
    if variant not in {"scalar", "four"}:
        raise ValueError("unknown kernel")
    device = rgb.device.index
    with torch.cuda.device(device), cp.cuda.Device(device):
        out = torch.empty(rgb.shape[:-1], device=rgb.device, dtype=torch.float32)
        stream = torch.cuda.current_stream(device)
        # A contiguous slice can begin on an unaligned address.
        vector = variant == "four" and rgb.data_ptr() % 4 == 0 and out.data_ptr() % 16 == 0
        width = 4 if vector else 1
        blocks = (out.numel() + 256 * width - 1) // (256 * width)
        kernel = _kernel("gray_four" if vector else "gray_scalar", device)
        stream_ptr = cp.cuda.ExternalStream(stream.cuda_stream, device_id=device)
        kernel((blocks,), (256,), (np.uint64(rgb.data_ptr()), np.uint64(out.data_ptr()),
                                   np.uint64(out.numel())), stream=stream_ptr)
        rgb.record_stream(stream)
        return out
