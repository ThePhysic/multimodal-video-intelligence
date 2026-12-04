# Recorded walkthrough

Search **“someone waving their arms”** with the split set to **dev**. The local explorer ranks the selected indoor interval fourth. At 14.20–19.60 s, the publisher labels the action as waving. The baseline predicts clapping with a 74.0% model score. The updated ONNX model predicts waving with a 69.1% model score. [Actual model outputs and source identity](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/deployment/flagship.json)

![Genuine local browser capture of the development query and the selected clip's source interval and predictions. Video playback is hidden.](demo/assets/explorer-search.png)

Enable **Development failures** to inspect the 17 confirmed errors used as queries against a separate training-actor pool. The screenshot shows a reviewed development export. The training experiment used its own versioned manifest, adding 48 publisher-labeled clips per arm. Targeted acquisition reached 395/432 correct versus 380/432 for random acquisition. Waving recall was 116/144 versus 117/144. [Matched-budget protocol and intervals](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/perception.md)

![Genuine local browser capture showing Development failures enabled, the selected result, and one successful reviewed export.](demo/assets/explorer-export.png)

The updated model reached deployment through a checked ONNX export. The registry exercised rollback and label reconciliation on the development split. Both timestamp-paced GPU runs processed 1,183 windows with zero drops. NVIDIA board energy estimates were 0.360 J per prediction for PyTorch and 0.342 J for TensorRT. These measurements include idle and other board activity. [Deployment report and telemetry](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/deployment.md)

![Frozen-test accuracy, paired actor-level intervals, saturated GPU energy, and sampled board power during paced replay.](demo/assets/learning-resources.png)

The explorer captures omit source media and show actual API results and local controls. The figures use committed benchmark data. The static HTML edition includes the artifact identities and links to the original evidence. [Serve the static demo](release.md#serve-the-recorded-demo) · [Original media reproduction](reproduce.md#replay-the-flagship-workflow) · [Attribution](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/NOTICE.md)
