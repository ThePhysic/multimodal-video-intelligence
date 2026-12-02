# Multimodal Video Intelligence & Accelerated Inference Platform

Search a collection of real recordings, find a model failure, acquire similar training examples and deploy the resulting classifier on a GPU. P3 follows the same model from a source video interval through a versioned dataset, PyTorch training, ONNX export, TensorRT compilation and monitored streaming inference.

**Try the failure case.** The query `someone waving their arms` retrieves an indoor development clip at rank four. At 14.20–19.60 s, the baseline classifies the action as clapping. The updated model predicts waving. The flagship command regenerates the playable clip from its original AVI and verifies the SHA-256 of the 234-clip training manifest. The observed subject is excluded from that training set. [Replay instructions](docs/reproduce.md#replay-the-flagship-workflow) · [Recorded prediction and provenance](reports/deployment/flagship.json)

![Held-out model performance and input-pipeline timings](reports/perception/study.png)

## Measured results

| Question | Result |
|---|---|
| Can the video pipeline scale locally and preserve its outputs? | Four Daft workers processed 1.802 source video hours at a median 211.39 video hours per wall hour, versus 49.03 serially. All six rebuilds produced the same 1,194-clip manifest. [Corpus study](reports/corpus.md) |
| How much quality does the cheaper annotator retain? | Adapted CLIP scored 85.0% on the three-action test. Distilled TinyCLIP scored 84.3%. Annotation wall time on a matched sample fell from 19.93 to 9.64 seconds per source video hour. [Annotation and retrieval study](reports/vision.md) |
| Does failure-driven curation improve the model? | At 48 added labels per arm, targeted selection scored 395/432 overall and random selection scored 380/432. Random selection correctly identified one more waving clip. [Downstream study](reports/perception.md) |
| Which inference path wins? | At batch 16, the timed TensorRT FP16 engine delivered 12,361 clips/s versus 5,839 for PyTorch FP32 and changed one test decision. A separate FP16 build preserved all 432 decisions. At batch one, ONNX Runtime CPU had the lowest median model-request latency. [Backend comparison](reports/acceleration/README.md) |
| Does custom CUDA improve the video application? | At batch 16, fused RGB preprocessing took 39.56 µs versus 535.89 µs for eager CUDA kernels. The paired end-to-end interval included zero when reading clips from original AVIs. Decode and resize dominated that path. [Kernel and pipeline evidence](reports/acceleration/README.md) |

Measurements use a single workstation with an AMD Ryzen 9 7940HS and an NVIDIA RTX 4060 Laptop GPU. The KTH clips provide publisher-labeled temporal events. A separate TUM Pioneer recording provides real robot RGB, depth and motion capture. Each modality retains its timestamps and missing observations. [Dataset card](docs/dataset-card.md)

## Run a query from the release

From a fresh checkout with Python 3.12, these commands install the bundled 1,194-clip search index and run a cached text query. The output includes source references, time intervals, versioned estimates and similarity scores.

```bash
python -m pip install -e .
python -m p3.vision_release install
python -m p3 search "someone waving their arms" --scene indoor --limit 3
```

For playback, acquire the publisher media using the pinned corpus environment. For inference, the repository includes compact trained checkpoints and a verified ONNX export. The reproduction guide covers one-command failure replay, browser export, training from a new search, native SDK setup, and GPU serving. [Reproduction guide](docs/reproduce.md) · [Native SDK](docs/native-runtime.md)

## Follow the implementation

```mermaid
flowchart LR
    A[KTH / TUM recordings] --> B[Decode and synchronize]
    B --> C[Daft clip corpus]
    C --> D[Temporal VLM adapters and hybrid index]
    D --> E[Review and export dataset]
    E --> F[Train and evaluate CNN]
    F --> G[Registry and validated exports]
    G --> H[Python / C++ inference]
    H --> I[Confirmed development failures]
    I --> E
```

- **Multimodal data research.** The semantic index combines an eight-frame representation with action and setting estimates. A separately validated teacher supplies soft training targets for the student. Seven independently specified queries have publisher-derived relevance judgments. [Annotation model card](docs/annotation-model-card.md) · [Index release](release/vision/README.md)
- **GPU and native engineering.** The C++17 SDK initializes ONNX Runtime directly and accepts decoder-supplied RGB. TensorRT FP32 and FP16 configurations share the frozen checkpoint. CUDA C++ preprocessing, profiler traces, guarded device buffers and host sanitizer tests expose the speed and correctness of individual operations. [Profiling report](reports/acceleration/README.md)
- **Deployment and reliability.** Content-addressed caches recover interrupted recordings. The registry links promoted models to their source datasets. A bounded streaming runtime tracks tail latency, drops and deadlines. Retrospective labels identify genuine failures, and an exercised rollback restores the previous version. [Architecture](docs/architecture.md) · [Lifecycle evidence](reports/deployment/lifecycle.json)

The reports retain negative results, precision changes, measurement boundaries and hardware gaps. [Technical report](reports/README.md) · [Validation and CI](docs/validation.md) · [Perception model card](docs/perception-model-card.md)
