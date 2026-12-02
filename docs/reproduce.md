# Reproduce the platform

Run from a checkout of this repository. Python 3.12, a Linux x86-64 workstation or WSL2, and sufficient disk for local media and CUDA wheels match the main study. The recorded vision study ran on Windows with the same source tree and relative paths. Raw video, acquired upstream weights, hardware-specific engines and detailed stream logs live under the ignored `work/` directory. The release stores the compact models, annotation index and research evidence in Git.

## Use the measured release

For CPU inference and browsing, create a virtual environment. Keep the data-building environment below separate when reproducing the exact corpus fingerprint.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environments/research.txt
python -m pip install --no-deps -e .
python -m p3.vision_release install
python -m p3 search "someone waving their arms" --scene indoor --limit 3
version=$(python -m p3.release register --arm targeted)
python -m p3 promote "$version"
python -m p3 health --backend onnx
python -m p3 trace --version "$version"
```

Switch the torch index to `https://download.pytorch.org/whl/cu126` for the measured GPU build of PyTorch 2.9.1. For arbitrary text queries, install the vision dependencies and run `python scripts/vision_fetch.py`. The seven precomputed queries and structured filters work directly with the released index.

## Acquire recordings

```bash
python3.12 -m venv .venv-corpus
source .venv-corpus/bin/activate
python -m pip install -r environments/corpus.txt
python -m p3.corpus acquire
python -m p3.corpus build --workers 4
python -m p3.data_tum
```

The exact source manifest for the release contains 1,194 clips and has SHA-256 `00a35dec04555bdb5cdb4065dc51374818b38e4632d962ca5b6efc26069ec409`. Changes to the decoder or sampling library can produce a new generation. The dataset card identifies publisher URLs, licenses, train/dev/test grouping, exclusions and synchronization tolerance. The corpus benchmark runs separately against a scratch cache. [Dataset card](dataset-card.md)

## Replay the flagship workflow

With the corpus built and the released index installed, return to the research environment. Register the reference checkpoints, replay the baseline on development actors with retrospective labels, promote the targeted model, exercise rollback, and leave the targeted version active. The flagship script finds a confirmed failure using a semantic query, regenerates a playable MP4 from the recording, hashes every selected training clip, reproduces the training manifest, and executes both model versions.

```bash
source .venv/bin/activate
python -m p3.lifecycle_study
python -m p3.flagship
python -m p3 view
```

Open `http://127.0.0.1:8765`. Search for `someone waving their arms` and select **Development failures**. Inspect the recording and timestamp, play the source interval, and export selected results. The `train`, `dev` and `test` assignments survive export. Only training subjects are eligible for model fitting.

To exercise a new search through deployment, run `python -m p3.search_training_demo`. It selects eight training hits for each of three queries, verifies the export, trains a separate checkpoint, evaluates on development actors, registers the ONNX export and predicts on a development clip. The reference deployment stays pinned while the new model is evaluated. To consume a reviewed dataset in Arrow, Daft or another trainer, run `python -m p3 export-parquet MANIFEST.json` in the corpus environment. Each row retains the source interval, tensor checksum, labels and split. The Parquet schema records the original manifest identity and selection criteria.

For a custom experiment, pass the manifest path returned by `export-search` to `train-manifest`, then pass the reported run ID to `register-run`.

```bash
python -m p3 export-search "someone walking" --split train --limit 16
python -m p3 train-manifest work/datasets/<manifest-id>.json --epochs 5 --device cuda
python -m p3 register-run <run-id>
```

Replace the angle-bracket placeholders with the printed identifiers. A single-action export can exercise the interfaces. Use a training set with class coverage when comparing model quality.

The viewer checks that the index and perception study reference the loaded catalog. Each reviewed export records the search that returned its selected clips. Playback verifies the recording checksum and preserves the presentation time between source frames, including variable-rate video.

Curated training run IDs include the training manifest, development rows, model implementation, device and training settings. Repeating an intact run reuses the recorded result. Repeating a run with a damaged checkpoint or export rebuilds it from verified tensors.

## Repeat the research

| Experiment | Run from checkout |
|---|---|
| Matched serial and Daft decode | `python -m p3.corpus benchmark --workers 4 --repeats 3` in the corpus environment |
| Annotation, adaptation, distillation, retrieval | Follow the pinned checkpoints and commands in [the annotation study](annotation.md) |
| Controlled data curation and training | `python -m p3 study --device cuda` |
| Training efficiency and plots | `python -m p3 training-efficiency --device cuda` then `python scripts/perception_figures.py` |
| C++ SDK, ONNX Runtime, TensorRT, CUDA profiling and power | Follow the dedicated Linux environment and commands in [the native runtime guide](native-runtime.md) |
| Robot stream and telemetry | `python -m p3.robot_replay` then `python -m p3.deploy_study work/robot-replay.mkv --backend tensorrt --precision fp16` in the acceleration environment with a promoted targeted release |

Record the workstation and device state when repeating timings. Compare at the reported batch sizes, precision, window construction and measurement boundaries. Numeric equivalence, accuracy and saved input identities are appropriate reproduction checks. Elapsed times and floating-point ordering can vary across devices.

## Serve and monitor

On a deployment change, the HTTP service exercises preprocessing, inference and postprocessing before reporting readiness. Warm-up is excluded from the request counters.

```bash
python -m p3.service --backend onnx --device cpu
```

The server listens on loopback port 8781. `GET /health` reports process liveness. `GET /ready` loads the active model and returns its execution configuration. Send exactly 98,304 RGB bytes to `POST /predict` as `application/octet-stream`. The array layout is eight adjacent 64×64 RGB images. The endpoint limits admitted connections, serializes model execution and refreshes the active version between requests. `python -m p3 rollback` restores the previous registry promotion. Keep this unauthenticated research service on loopback or a trusted network.

```bash
docker build -t p3-perception:kth-v1 .
docker run --rm --gpus all -p 127.0.0.1:8781:8781 p3-perception:kth-v1
```

The image includes the compact targeted release and uses the GPU PyTorch path. Initializing that SDK backend disables PyTorch's process-wide TF32 convolution and matmul policies to match the strict FP32 numerical reference. To stream a recording, run `python -m p3 stream SOURCE.avi work/streams/new-run.jsonl --device cuda`. The CLI writes one line per serviced window and a terminal summary. Each log name identifies one run. For labeled evaluation, use `python -m p3 replay dev work/new-dev.jsonl` and `python -m p3 reconcile work/new-dev.jsonl --export-failures`. `p3 drift` compares two prediction distributions using Jensen–Shannon divergence.
