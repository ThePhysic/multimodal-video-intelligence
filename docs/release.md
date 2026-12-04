# Release guide

The project is published in Git as source, compact research artifacts and independently inspectable evidence. The Python distribution remains `p3-video-intelligence` and its command is `p3`. Use the full checkout to access `configs/`, `release/`, native SDK sources and experiment reports.

## Build the Python distribution

```bash
python -m pip install -e '.[dev]'
python -m build
python -m twine check --strict dist/*
```

The wheel ships Python modules, the explorer HTML, the CUDA C++ source used by the Python preprocessing backend and the software license notices. Build and run the native C++ SDK from the checkout. [Native integration](native-runtime.md)

## Artifact inventory

| Artifact | Contents and boundary |
| --- | --- |
| `release/vision/` | About 3.1 MiB. The largest current Git blob is the 2.33 MiB clip embedding matrix. This generation also holds annotation rows, cached query vectors and two temporal adapters. [Index checksums and use terms](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/release/vision/README.md) |
| `release/kth-v1/` | Three small trained checkpoints at about 111 KiB each, a validated 106 KiB ONNX export, compressed training manifests, evaluation summary and checksum inventory. [Checksum inventory](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/release/kth-v1/checksums.json) |
| `reports/` | Frozen evaluation summaries, individual predictions, telemetry, profiler traces and reproduction evidence. The Docker receipt describes the measured image at its recorded source hashes. [Technical report](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/README.md) |
| `docs/demo/` | Static walkthrough, factual provenance, measured figures and browser captures with playback omitted. Review these assets and [attribution](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/NOTICE.md) when preparing a release. |
| `work/` | Local and ignored. Publisher media, sample tensors, acquired base weights, hardware-specific plans, benchmark scratch data and runnable stores. |

Keep the committed binary releases and reports under their existing identities. A model or corpus rebuild produces its own research artifacts. Update integrity receipts as part of an intentional research release.

## Serve the recorded demo

GitHub Pages serves the recorded walkthrough from `main:/docs`. The HTML uses relative asset paths and displays committed predictions and telemetry. Inference and original media playback run through the local research workflow. [Interactive Walkthrough](https://thephysic.github.io/multimodal-video-intelligence/demo/) · [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Preview the same files locally from the repository root.

```bash
python -m http.server 8000 --directory docs
```

Open `http://127.0.0.1:8000/demo/`. GitHub Actions lists the Pages deployment alongside the project validation workflow. Use the deployment run to verify the commit after updating walkthrough assets. [GitHub Actions](https://github.com/ThePhysic/multimodal-video-intelligence/actions) · [Markdown walkthrough](walkthrough.md)

To regenerate the static page and plots from committed reports, use the same Python 3.12 environment with the figures extra.

```bash
python -m pip install -e '.[figures]'
python scripts/recorded_demo.py
python scripts/release_figures.py
```

The original visual report scripts remain available through the [reproduction guide](reproduce.md#repeat-the-research). To recapture the explorer images, launch the local explorer after reproducing its corpus and index, then run `node scripts/capture_explorer.cjs` with Playwright and Chromium installed. The capture script only allows the loopback explorer page, search and export API requests.

The [1280 × 640 social card](demo/assets/social-preview.png) is ready for the repository's social preview setting. It uses original typography and two values generated from the recorded study.
