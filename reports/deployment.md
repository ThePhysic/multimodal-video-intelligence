# Workstation deployment and resource efficiency

The public walkthrough displays recorded predictions, benchmark figures and telemetry from the workstation deployment. For original clip playback and model execution, use the local reproduction workflow. [Interactive Walkthrough](https://thephysic.github.io/multimodal-video-intelligence/demo/) · [Local reproduction](../docs/reproduce.md#replay-the-flagship-workflow)

The tracked targeted checkpoint and ONNX export were registered with their frozen study and 234-clip dataset manifest. An ONNX Runtime CPU check compared exported logits to PyTorch before registration. Replaying 384 development clips through the baseline yielded 24 confirmed errors, including the 17 waving-as-clapping queries used by the curation experiment. The updated ONNX deployment made 11 errors on those same observations. Rollback restored the original deployment identity. [Deployment events and lineage](deployment/lifecycle.json)

## Timestamp-paced robot replay

The runtime received 1,225 RGB frames from the TUM Pioneer sequence over 72.09 seconds of source time. A locally generated H.264 replay preserved each RGB timestamp within 0.50 ms. At each new frame after the first 42 observations, the runtime sampled eight positions in the most recent 43-frame window. Two sequential runs used the same registered checkpoint. PyTorch used FP32 and TensorRT allowed FP16 tactics with the custom CUDA C++ preprocessing operation. This robot recording supplies timing and resource observations for the KTH action classifier. [Input identity and timestamp validation](deployment/robot-replay.json)

| Measurement | PyTorch FP32 | TensorRT FP16 |
|---|---:|---:|
| Predictions / eligible windows | 1,183 / 1,183 | 1,183 / 1,183 |
| Wall time | 72.13 s | 72.12 s |
| Prediction rate | 16.40 windows/s | 16.40 windows/s |
| Median / P95 / P99 latency | 4.5 / 9.8 / 14.1 ms | 4.2 / 10.0 / 15.5 ms |
| Missed 40 ms deadlines | 1 | 2 |
| Dropped windows | 0 | 0 |
| Peak queued windows / configured capacity | 1 / 2 | 1 / 2 |
| GPU board energy / power sample coverage | 425.62 J / 72.16 s | 404.67 J / 72.11 s |
| Estimated GPU board energy per prediction | 0.360 J | 0.342 J |
| Temperature / observed board memory | 54.5–57.4 °C / 369 MiB | 53.7–56.3 °C / 347 MiB |

Latency starts at the scheduled presentation time of the final frame in each window. It includes lateness at delivery, resize, queueing, normalization, device transfers, inference and result construction. The preceding observation history accumulates separately. A 43-frame window spans about 2.5 seconds at this input's mean rate. The quantile histogram rounds up to 0.1 ms. GPU context initialization, model loading and one warm-up call precede streaming. TensorRT loaded the same local plan used for the frozen accuracy recheck. [PyTorch run and 150 telemetry samples](deployment/stream-torch-fp32.json) · [TensorRT run and 152 telemetry samples](deployment/stream-tensorrt-fp16.json) · [Engine identities and accuracy](acceleration/backend-quality.json)

The Linux process consumed 9.45 CPU-seconds for PyTorch and 9.51 for TensorRT. Peak lifetime process RSS reached 0.95 and 0.87 GiB, respectively. The monitor matched the CUDA device UUID to the NVIDIA telemetry source. The power integral spans the actual readings around each replay and includes idle time and other board activity. The per-prediction estimate divides average sampled power by measured prediction rate. With one sequential run per configuration, these measurements describe the observed sessions. [Batch resource measurements](acceleration/sustained.json)

## Overload behavior

Replaying the first 400 frames without pacing produced 358 eligible windows. With queue capacity one, the runtime processed 146 and evicted 212 stale windows. Queue depth remained bounded at one. The source interval and final frame identifier accompany each serviced prediction. [Burst replay summary](deployment/overload.json)

```bash
python -m p3.robot_replay
python -m p3.deploy_study work/robot-replay.mkv --backend torch --precision fp32
python -m p3.deploy_study work/robot-replay.mkv --backend tensorrt --precision fp16
python -m p3 stream work/robot-replay.mkv work/streams/new-burst.jsonl --device cuda --backend tensorrt --precision fp16 --unpaced --capacity 1 --max-frames 400
```

The deployment evidence covers the RTX 4060 Laptop GPU. Jetson-class hardware, total-device power draw and long-horizon thermal equilibrium remain unvalidated. SDK input constraints and backend compatibility are documented in the [native guide](../docs/native-runtime.md) and [reproduction guide](../docs/reproduce.md).
