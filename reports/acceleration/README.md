# Workstation inference and kernel study

The study evaluates the targeted three-class action classifier on its frozen KTH test split. Every backend consumes the same eight grayscale samples with the same normalization and class order. The workstation has an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of device memory. Runs use WSL2 Linux, CUDA-enabled PyTorch 2.9.1, ONNX Runtime 1.22.0 and TensorRT 10.13.3.9. The [native integration guide](../../docs/native-runtime.md) gives exact reproduction commands and native API semantics.

![Measured backend throughput and accuracy, preprocessing kernel duration, and end-to-end replay latency](accuracy-throughput-latency.png)

## Results

| Backend | Test clips correct / 432 | Largest absolute logit change vs PyTorch | Batch 1 median (ms) | Batch 16 throughput (clips/s) |
| --- | ---: | ---: | ---: | ---: |
| PyTorch CUDA FP32 | 395 | 0 | 1.639 | 5,839 |
| ONNX Runtime CPU FP32 | 395 | 5.72e-6 | 0.520 | 2,002 |
| ONNX Runtime CUDA FP32 | 395 | 2.38e-6 | 1.344 | 6,335 |
| TensorRT FP32 | 395 | 2.86e-6 | 0.969 | 8,004 |
| TensorRT FP16 allowed | 394 | 0.00596 | 1.061 | 12,361 |

The single-thread CPU runtime returned the fastest median for one small 64 × 64 clip. At batch 16, TensorRT with FP16 tactics processed 2.12 times the PyTorch throughput. One additional handwave was classified as a clap. FP32 TensorRT retained all decisions. Session creation, first request and warmed percentiles are recorded separately. [Backend measurements and export identities](backends.json)

Rechecking the original FP16 plan by digest reproduced its changed decision on `person06_handwaving_d2_0373_0478`. A separate FP16 build with the same configuration preserved all 432 reference decisions and reached a maximum absolute logit difference of 0.00664. The timing table uses the original engine. The workstation robot replay uses the rebuilt engine. To repeat the quality comparison, run `python -m scripts.acceleration_study --sections quality`. The comparison includes the original plan when that exact local artifact is available. [Frozen predictions, confusion matrices and plan identities](backend-quality.json)

| Batch | Eager preprocessing (µs) | Scalar CUDA (µs) | Four pixels per CUDA thread (µs) | Eager preprocessing plus model (µs) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 50.09 | 9.42 | 10.13 | 536.02 |
| 16 | 535.89 | 62.66 | 39.56 | 2,130.96 |

At batch 16, the standalone eager preprocessing kernels took roughly a quarter of the GPU time measured for the complete device path. Fusing the conversion, reduction and normalization eliminated two launches and their intermediates. Processing four pixels per thread reduced launch grid size fourfold, raised register use from 14 to 26 per thread, and reached 92.8 GB/s of effective input/output bandwidth. The scalar variant was marginally faster at batch 1. [Kernel data](kernels.json) · [Eager profile](batch16-eager.trace.json.gz) · [Fused profile](batch16-four.trace.json.gz) · [Full-model timeline](batch16-reference-model.trace.json.gz)

Opening and decoding a recording dominated one-clip retrieval requests. Mean decode/resize time was 94.58 ms out of 98.67 ms for eager PyTorch. Median end-to-end latency was 92.13 ms for eager PyTorch, 89.32 ms for PyTorch with the four-pixel kernel and 93.81 ms for TensorRT FP16 with that kernel. The paired mean change from eager PyTorch was −1.71 ms for fusion alone (95% interval −6.80 to +1.99 ms), and −0.35 ms for the TensorRT path (−3.83 to +4.07 ms). Both intervals include zero. Reusing decoded windows matters for this workload. [Per-request timings and paired comparisons](decode-to-result.json)

The native SDK also ran three source-decoded held-out windows through fresh C++ CPU and CUDA sessions. Each returned the expected class, source timestamp and logits within the 1e-4 absolute/relative check. [Native replay evidence](native-replay.json)

| Batch-1 host RGB to probabilities | Clips in 30 seconds | Median (ms) | Mean GPU board W | GPU board mJ/clip | Peak sampled board memory above preload (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32, eager preprocessing | 14,900 | 1.615 | 11.03 | 22.22 | 138.62 |
| TensorRT FP16, four-pixel preprocessing | 25,235 | 0.946 | 10.10 | 12.01 | 116.62 |

On this warm repeated-clip workload, the TensorRT path reduced measured board energy per clip by 46%. Board temperature ranged from 49 to 51 °C in both 30-second observations. These samples establish short sustained behavior. Longer runs and external instrumentation would be needed to characterize thermal equilibrium and total system energy. [Raw telemetry and resource measurements](sustained.json)

## Measurement boundaries

- **Backend quality and throughput.** Compare host FP32 input through host logits with preloaded models, at batch 1 and 16. Each timing follows 20 warm-up requests and covers 120 synchronized requests. The host-to-host path includes the backend's input validation, transfers and result allocation where applicable. Numerical comparisons and task accuracy use all 432 held-out clips, including the last partial batch. TensorRT uses a dynamic profile with minimum 1, optimum 8 and maximum 32. FP16 allows the builder to choose low-precision tactics. Model input/output and external softmax remain FP32.
- **Device profile.** CUPTI records actual CUDA kernel durations on 12 iterations following eight warm-ups per configuration. Device times sum the reported durations of kernels launched by each operation. Full model traces include temporal differencing, convolutions, normalization and classification. Compressed Chrome traces include CPU operators, CUDA launches, copies and device execution. Full profiler exports are regenerated under ignored artifact storage.
- **Decode-to-result latency.** Replay 18 frozen, randomly chosen held-out clips from their original AVI containers, with three replays per clip and randomized backend ordering within each block. Each request opens the file, decodes sequentially to its final selected frame, resizes the eight samples, transfers RGB to GPU, normalizes, runs the model and returns host softmax scores. Each source window is checked pixel-for-pixel against the corpus artifact. Reopening a warm file for each query models clip retrieval. Continuous bounded replay is evaluated separately in the deployment report. Reported percentiles describe this workload with repeated clips.
- **Sustained resource use.** Start each configuration in a fresh process. After 40 warm-up calls, process one held-out host RGB clip repeatedly at batch 1 for 30 seconds without rate limiting. Measure end-to-end host RGB to host probabilities, sample NVML approximately every 100 ms, and integrate reported GPU board power over the inference interval. Board energy includes idle and display demand. Sampled board memory includes other resident allocations and WDDM. This is a laptop GPU experiment. Physical edge deployment requires its own hardware run.

Final timing began after the corpus and training benchmarks released the host. Docker Desktop downloaded serving-image wheels in the background, adding network and container-storage activity. Decode latency intervals use a paired recording-level bootstrap with 2,000 resamples and keep repeated measurements together. The first TensorRT build was a separate preflight run during CPU corpus processing. Its single build observation is recorded per precision in [engine-build.json](engine-build.json).

## Kernel validation

The baseline performs uint8-to-float conversion, a three-channel reduction and scalar division as eager tensor operations. The CUDA scalar kernel reads three input bytes and writes one float per pixel. The four-pixel variant reads three packed words and writes a float4, reducing instruction and address calculation overhead per pixel. Both perform seven compulsory bytes of global memory traffic per output pixel. Inputs are contiguous, each output pixel has one writer, and the final thread handles incomplete groups. The vector path checks pointer alignment and falls back to a scalar kernel for unaligned contiguous input.

GPU tests compare both variants to a float32 reference at absolute tolerance 1e-7. They cover odd sizes, single-pixel tensors, multiple batches, unaligned views, a non-default stream, guarded output allocations and invalid arguments. CTest executes the same CUDA indexing implementation under host address and undefined-behavior sanitizers for 26 shape/variant combinations. The WSL2 host's WDDM debugger interface prevented an instrumented NVIDIA Compute Sanitizer run. On-device memcheck coverage remains unverified.

The versioned JSON reports preserve the individual measurement definitions, precision settings, artifact hashes, class ordering, sample selection and software versions. Compare the single-kernel timings to full application latency before selecting a runtime configuration.
