# Native inference and CUDA experiments

The C++17 SDK loads the project's ONNX classifier directly into an ONNX Runtime session. It accepts an eight-frame window of packed RGB pixels from a camera or decoder. The CPU execution provider supports development and CI. The CUDA provider places the model on GPU 0. Both paths reuse host input and output tensors.

## Build the SDK

Run these commands from the checkout on Linux x86-64 with CMake, a C++17 compiler, curl and Python 3.12. A CPU build uses `onnxruntime==1.22.0`. The GPU environment below uses the matching GPU wheel.

```bash
python -m pip install numpy onnx==1.17.0 onnxruntime==1.22.0 pytest
bash scripts/acceleration_build.sh
P3_NATIVE_TESTS=1 python -m pytest -q tests/test_backend_native.py -k cpu
```

The build checks four release-header SHA-256 digests and links the library distributed in the Microsoft ONNX Runtime wheel. CMake also accepts `-DORT_INCLUDE=...` and `-DORT_LIBRARY=...` for an existing SDK installation. The included executable provides a decoder-independent smoke test.

```cpp
#include "p3/runtime.hpp"

// Pass the verified export path and model revision from the deployment registry.
p3::Runtime model(onnx_path, model_version, p3::Device::cuda);
auto prediction = model.submit(rgb.data(), rgb.size(), frame_id, observation_seconds);
```

The caller supplies exactly 98,304 bytes in temporal, row, column, RGB order. Each of the eight samples is 64 × 64. `submit` copies and normalizes the input synchronously and returns owned logits, the winning class index, its softmax score, the model version, source observation time and request latency. Classes are handclapping, handwaving, walking in that order. Use the sample timestamps in the clip manifest to reproduce an annotated window. The classifier accepts observed windows from the streaming SDK as well.

Each instance owns its session and buffers. Calls from multiple threads on one instance serialize. The elapsed time includes time spent waiting for its mutex. Independent sessions can execute concurrently. Destruction releases the session and buffers. Invalid sizes, invalid timestamps, runtime errors and nonfinite predictions propagate as exceptions. The caller supplies the source observation clock. `completed()` counts successful submissions.

## GPU build and research run

These are the workstation environment pins. The instructions require a Linux x86-64 CUDA 12 compatible NVIDIA system. TensorRT engine builds specialize to the local GPU and runtime. The wheel downloads amount to several gigabytes. Activate a dedicated virtual environment before installation.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.2.6 av==15.1.0 onnx==1.17.0 onnxruntime-gpu==1.22.0 \
  cupy-cuda12x==13.6.0 nvidia-ml-py==13.580.82 pytest==8.4.2
python -m pip install tensorrt-cu12==10.13.3.9 --extra-index-url https://pypi.nvidia.com
python -m pip install matplotlib==3.10.7
source scripts/acceleration_env.sh
bash scripts/acceleration_build.sh
P3_NATIVE_TESTS=1 python -m pytest -q tests/test_backend*.py
# Requires the completed corpus and targeted training run.
python -m scripts.acceleration_study --seconds 30
python -m scripts.acceleration_plot
```

The corpus integration opens publisher video files and validates held-out decoded windows against the exported RGB arrays. The benchmark expects `work/clips.jsonl`, `work/models/targeted.pt` and `work/models/targeted.onnx`. It writes portable summaries and compressed Chrome trace events to `reports/acceleration/`. TensorRT plans contain executable code. Keep `work/engines` private to the application and load only trusted, locally built plans. Rebuild a plan after changes to the driver or runtime.

Each local `.p3plan` cache entry binds its serialized plan to the device and build settings and records the plan SHA-256. The runtime rebuilds mismatched or damaged entries. The SDK records the actual plan digest in the runtime configuration because independent TensorRT builds can produce different decisions on borderline clips. [Measured FP16 rebuild](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/acceleration/backend-quality.json)

## Execution interfaces

`OnnxBackend(path, device="cuda")` and `TensorRTBackend(path, precision="fp16", cache_dir=...)` expose `predict(numpy_array)`. Each accepts finite float32 [N,8,64,64] normalized clips and returns independent host logits. TensorRT supports 1–32 samples and allows FP16 tactics when selected. Its public input and output remain FP32. The SDK serializes execution-context use and synchronizes the CUDA stream before returning. The CUDA EP and TensorRT FP32 configuration disable TF32 in the Python benchmark.

`TensorRTBackend.predict_rgb(clips)` moves packed RGB input to GPU, fuses channel reduction, uint8 conversion and normalization into one CUDA C++ launch, and returns host logits. `p3.backends_cuda.preprocess(rgb)` exposes the kernel on the calling torch stream. `TensorRTBackend.run(tensor)` orders its private execution stream after that stream and accepts the output directly in GPU memory. The fused operation supports contiguous device tensors of arbitrary nonempty [N,T,H,W,3] size. A scalar implementation covers unaligned views. The four-pixel variant loads three packed words per thread. One thread writes one packed group of four floats and checks the tail. This operation requires no cross-thread synchronization or shared memory.

The SDK runs the single-source CUDA C++ implementation using NVRTC, distributed in the pinned GPU environment. The native CTest harness compiles its indexing arithmetic with AddressSanitizer and UndefinedBehaviorSanitizer and exercises edge dimensions and overlaunched thread blocks. GPU tests check real device results at odd dimensions, unaligned contiguous offsets and on a non-default stream. NVIDIA Compute Sanitizer 12.6.77 on the tested WSL2 host reported a disabled WDDM debugger interface and could not instrument the process. The host and device tests have different coverage.

See the [Microsoft CUDA EP documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) and [NVIDIA TensorRT Python installation guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/install-pip.html).
