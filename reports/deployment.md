# Workstation deployment and resource efficiency

The tracked targeted checkpoint and ONNX export were registered with their frozen study and 234-clip dataset manifest. An ONNX Runtime CPU check compared exported logits to PyTorch before registration. Replaying 384 development clips through the baseline yielded 24 confirmed errors, including the 17 waving-as-clapping queries used by the curation experiment. The updated ONNX deployment made 11 errors on those same observations. Rollback restored the original deployment identity. [Deployment events and lineage](deployment/lifecycle.json)

## Timestamp-paced robot replay

The runtime received 1,225 RGB frames from the TUM Pioneer sequence over 72.09 seconds of source time. A locally generated H.264 replay preserved each RGB timestamp within 0.50 ms. At each new frame after the first 42 observations, the runtime sampled eight positions in the most recent 43-frame window and submitted them to the registered TensorRT FP16 deployment. The SDK used the custom CUDA C++ preprocessing operation. This robot recording supplies no reference labels for the KTH action taxonomy. [Input identity and timestamp validation](deployment/robot-replay.json)

| Measurement | Observed |
|---|---:|
| Predictions / eligible windows | 1,183 / 1,183 |
| Wall time | 72.16 s |
| Prediction rate | 16.39 windows/s |
| Median / P95 / P99 latency | 4.2 / 9.8 / 13.7 ms |
| Missed 40 ms deadlines | 1 |
| Dropped windows | 0 |
| Peak queued windows / configured capacity | 1 / 2 |
| GPU board energy over 72.08 s of sample coverage | 404.28 J |
| Estimated GPU board energy per prediction | 0.342 J |
| Temperature / observed board memory | 47.6–48.3 °C / 373 MiB |

Latency starts at the scheduled presentation time of the final frame in each window. It includes lateness at delivery, resize, queueing, normalization, device transfers, inference and result construction. The preceding observation history accumulates separately. A 43-frame window spans about 2.5 seconds at this input's mean rate. The quantile histogram rounds up to 0.1 ms. Initialization, engine building and one warm-up call precede streaming. [Stream summary, backend identity and 146 telemetry samples](deployment/stream-tensorrt-fp16.json)

The Linux process consumed 10.49 CPU-seconds during the monitored run. Peak lifetime process RSS was 5.61 GiB, including engine initialization. NVIDIA board telemetry includes other GPU activity. Integration uses actual sampling intervals and no idle subtraction. Source-paced energy per prediction includes the time spent waiting for new observations. The saturated batch workload has different duty cycle and throughput. [Batch resource measurements](acceleration/sustained.json)

## Overload behavior

Replaying the first 400 frames without pacing produced 358 eligible windows. With queue capacity one, the runtime processed 146 and evicted 212 stale windows. Queue depth remained bounded at one. The source interval and final frame identifier accompany each serviced prediction. [Burst replay summary](deployment/overload.json)

```bash
python -m p3.robot_replay
python -m p3.deploy_study work/robot-replay.mkv --backend tensorrt --precision fp16
python -m p3 stream work/robot-replay.mkv work/streams/new-burst.jsonl --device cuda --backend tensorrt --precision fp16 --unpaced --capacity 1 --max-frames 400
```

The deployment evidence covers the RTX 4060 Laptop GPU. Jetson-class hardware, total-device power draw and long-horizon thermal equilibrium remain unvalidated. SDK input constraints and backend compatibility are documented in the [native guide](../docs/native-runtime.md) and [reproduction guide](../docs/reproduce.md).
