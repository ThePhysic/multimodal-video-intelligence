# Validation

| Check | Evidence |
|---|---|
| Portable audit, Python 3.12 | 53 tests passed and nine environment-specific tests or modules were skipped on CPU. Both shipped releases installed and passed their digest checks. [Audit CI run](https://github.com/ThePhysic/multimodal-video-intelligence/actions/runs/46992057093) |
| Presentation release, clean Linux checkout | The CPU suite passed 53 tests with nine skips and reported 58% statement-and-branch coverage. The walkthrough loaded in desktop and mobile Chromium with all four referenced images and provenance links. [Release guide](release.md) |
| Native/GPU environment | 37 runtime tests passed across ONNX Runtime, TensorRT, CUDA, native integration, streaming and lifecycle. A final six-case run included the TensorRT output-shape regression. CTest exercised native indexing under host address and undefined-behavior sanitizers. [Coverage and limits](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/acceleration/README.md) |
| Full corpus recovery | All six serial/parallel rebuilds and a validating cache replay produced the same manifest. Abrupt worker termination, damaged cached tensors and conflicting sensor timestamps have separate regression tests. [Corpus measurements](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/corpus.md) |
| Chromium workflow | The live UI returned 17 confirmed development failures, played the 5.4-second source interval, and exported a selected clip to an immutable manifest. The browser reported zero JavaScript errors. |
| Controlled deployment | The registry reproduced the baseline failures on the development split, changed the active model, rolled back, restored the target and traced a prediction to its dataset. [Lifecycle record](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/deployment/lifecycle.json) |
| Packaged GPU service | Docker served the real flagship input over HTTP using the matching SDK source and registered checkpoint baked into the image. The largest probability difference from the ONNX reference was below 0.000001. [Image identity and response](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/deployment/container.json) |

The GitHub workflow installs the CPU dependencies on a Linux runner. It checks Python sources with Ruff and bytecode compilation, checks that the static walkthrough matches the reports, reports branch coverage, builds and tests the C++ CPU SDK, registers the targeted release, and validates the built wheel and source distribution. Use the separate GPU environment to reproduce TensorRT, GPU telemetry and hardware profiling. [CI workflow](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/.github/workflows/test.yml)

```bash
python -m pytest -q
bash scripts/acceleration_build.sh
P3_NATIVE_TESTS=1 python -m pytest -q tests/test_backend_native.py
python -m pytest -q tests/test_backend_cuda.py
```

The build script requires the ONNX Runtime version pinned in the native guide. The real-media experiments require the acquired data. Core regression tests generate small explicitly synthetic fixtures. [Native environment](native-runtime.md) · [CI definition](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/.github/workflows/test.yml)

To exercise Chromium, run `python -m p3 view`, install Playwright with Chromium, then run `node scripts/viewer_check.cjs`. The checker opens the local site, selects a real failure, advances the video, exports the clip and saves a local screenshot under `work/browser/`.

To test the built Docker image against the recorded flagship prediction, use a host environment with NumPy and Docker GPU support. Run `python scripts/check_image.py` after the corpus and flagship replay are available. It starts a temporary container on a loopback port, checks readiness, submits the original RGB tensor over HTTP, verifies its probabilities and SDK source identity, and stops the container.
