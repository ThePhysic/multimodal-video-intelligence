# Multimodal Video Intelligence

[![CI](https://github.com/ThePhysic/multimodal-video-intelligence/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/ThePhysic/multimodal-video-intelligence/actions/workflows/test.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](pyproject.toml)
[![Daft](https://img.shields.io/badge/Daft-parallel%20video%20processing-006B61)](reports/corpus.md)
[![C++17 and CUDA](https://img.shields.io/badge/C%2B%2B17-CUDA-176E48)](docs/native-runtime.md)
[![MIT software](https://img.shields.io/badge/Software-MIT-306859)](LICENSE)

Find recurring perception failures in video, turn them into versioned training sets, and measure how the updated model performs from source decode through GPU deployment. The repository connects a **Daft video pipeline**, **temporal CLIP retrieval**, a **controlled failure-driven training study**, and **native and accelerated inference**. Each step retains the data and model identities needed to reproduce it.

**[Interactive Walkthrough](https://thephysic.github.io/multimodal-video-intelligence/demo/)** · [Quick start](#quick-start) · [Technical report](reports/README.md) · [Documentation](docs/index.md)

The walkthrough uses recorded search results, predictions, and GPU telemetry.

## Measured results

| Workload | Observation | Measurement boundary |
| --- | --- | --- |
| Parallel video processing | **4.31× throughput** with four Daft workers, 211.39 versus 49.03 source-video hours per wall hour | Six matched rebuilds of 299 recordings produced the same 1,194-clip manifest. [Corpus study](reports/corpus.md) |
| Annotation distillation | **85.0% → 84.3%** action accuracy from adapted CLIP to distilled TinyCLIP. Annotation time fell from **19.93 to 9.64 s** per source-video hour | Accuracy on 432 actor-disjoint KTH clips. Timing uses the same 32 cached RGB clips and includes array reads through taxonomy probabilities. [Annotation and retrieval study](reports/vision.md) |
| Failure-driven curation | **395/432** correct with targeted selection versus **380/432** with random selection. **+3.47 pp**, 95% actor-bootstrap interval **+0.46 to +6.94 pp** | Same starting checkpoint and 48 added labels per arm. Targeted waving recall was **116/144** versus **117/144** with random selection. The interval conditions on one training seed and one random draw. [Training study](reports/perception.md) |
| TensorRT inference | **12,361 versus 5,839 clips/s** at batch 16, **2.12×** the PyTorch CUDA FP32 throughput | Warmed host tensor to host logits. The timed FP16 plan changed one frozen test decision. A separate build preserved all decisions. At batch one, ONNX Runtime CPU had the lowest median at **0.520 ms**. [Backend study](reports/acceleration/README.md) |
| CUDA RGB preprocessing | **39.56 versus 535.89 µs** at batch 16 for the four-pixel fused operation versus eager CUDA | Summed GPU kernel duration. Decode and resize dominated original-video replay, where the paired interval for the mean change included zero. [Kernel and replay measurements](reports/acceleration/README.md) |
| Timestamp-paced robot replay | Both backends processed **all 1,183 eligible windows** with zero drops. P99 was **14.1 ms** for PyTorch and **15.5 ms** for TensorRT, with **one and two** 40 ms deadline misses | About 72 s per run on an RTX 4060 Laptop GPU. Latency begins at the last frame's scheduled presentation. TUM supplies timing and telemetry for this workload. [Deployment report](reports/deployment.md) |

![Measured backend throughput, batch-one request latency, CUDA preprocessing and original-video decode-to-result latency](docs/demo/assets/inference.png)

## From a search result to a deployed model

Search **“someone waving their arms”** in the development split. The indoor interval at **14.20–19.60 s** appears at rank four. The baseline predicts clapping and the updated model predicts waving. The workflow uses confirmed development failures to find candidate examples from separate training actors. The frozen test stays actor-disjoint, and the lineage check reproduces the 234-clip training manifest. [Recorded walkthrough](docs/walkthrough.md) · [Flagship provenance](reports/deployment/flagship.json)

![Actual local explorer showing the ranked development results, selected source interval, and baseline and updated predictions. Source playback is hidden in this capture.](docs/demo/assets/explorer-search.png)

```mermaid
flowchart LR
    A["KTH recordings"] --> B["Daft decode and versioned clip cache"]
    B --> C["Temporal CLIP search and review"]
    B --> D["Baseline CNN"]
    D --> E["Confirmed development failures"]
    C --> F["Training-pool selection and manifest"]
    E --> F
    F --> G["Training and frozen evaluation"]
    G --> H["Registry and ONNX export"]
    H --> I["Python GPU serving and native C++ inference"]
    J["TUM RGB, depth and pose alignment"] --> K["Timestamp-paced RGB replay"]
    K --> I
    I --> L["Telemetry, label reconciliation and rollback"]
    L --> E
```

- **Data and vision.** Recording-level cache recovery, a versioned clip and embedding index, and a learned temporal adapter that uses frame order and change. Distillation uses teacher outputs on separate training actors. [Architecture](docs/architecture.md) · [Dataset card](docs/dataset-card.md) · [Annotation model card](docs/annotation-model-card.md)
- **Learning and systems.** Matched-budget acquisition, actor-level uncertainty, verified model exports, a CUDA C++ preprocessing operation, a C++17 ONNX Runtime SDK, and a bounded Python streaming runtime. [Study design](docs/study-design.md) · [Perception model card](docs/perception-model-card.md) · [Native SDK](docs/native-runtime.md)
- **Deployment.** Data and model digests survive registration, promotion and rollback. Label reconciliation reduced observed development errors from 24 to 11. The recorded container test exercised the real flagship input with a GPU. [Lifecycle evidence](reports/deployment/lifecycle.json) · [Container receipt](reports/deployment/container.json)

## Quick start

From a checkout with **Python 3.12**, install the base package in a virtual environment and query the released index. This path needs NumPy and the small index already in Git.

```bash
python -m pip install -e .
python -m p3.vision_release install
python -m p3 search "someone waving their arms" --split dev --limit 4
```

These fields identify the fourth JSON result, with times rounded to two decimal places.

```json
{
  "clip_id": "person01_handwaving_d4_0356_0490",
  "recording_id": "person01_handwaving_d4",
  "start_s": 14.2,
  "end_s": 19.6,
  "split": "dev"
}
```

| Goal | Requirements |
| --- | --- |
| Browse measured results | Open the recorded walkthrough in a browser. A Markdown version is available in the repository. [Interactive Walkthrough](https://thephysic.github.io/multimodal-video-intelligence/demo/) · [Markdown walkthrough](docs/walkthrough.md) |
| Run CPU inference | Python 3.12, pinned CPU PyTorch and ONNX Runtime, and the bundled checkpoint. Load and warm the model with the [CPU quick start](docs/reproduce.md#use-the-measured-release). |
| Play original clips and export selections | Build the KTH corpus with matching decoder pins, then run the [local explorer](docs/reproduce.md#replay-the-flagship-workflow). |
| Use native C++ or GPU backends | Linux x86-64 or WSL2, a C++17 toolchain and ONNX Runtime 1.22.0. CUDA and TensorRT runs need a compatible NVIDIA GPU and the pinned libraries. [Native guide](docs/native-runtime.md) |

The evaluation covers three staged actions and nine KTH test actors. TUM supplies aligned RGB, depth and pose. The measured classifier and deployment consume RGB, and the TUM replay has no reference action labels. Physical edge deployment and device-side Compute Sanitizer remain unverified. [Technical report](reports/README.md) · [Validation](docs/validation.md)

The software is MIT licensed. Datasets, upstream weights and research artifacts have their own terms and attribution. [License and notices](NOTICE.md)
