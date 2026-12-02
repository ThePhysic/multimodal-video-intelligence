# Architecture

```mermaid
flowchart TD
    K[KTH video + publisher interval labels] --> D[PyAV decode in Daft worker processes]
    T[TUM RGB / depth / motion capture] --> S[Timestamp alignment with signed residuals]
    D --> P[Content-addressed RGB windows + JSONL / Parquet]
    P --> V[CLIP-family annotation and text-image embeddings]
    V --> I[Versioned clip index]
    I --> Q[Search, play and export selected clips]
    P --> B[Baseline temporal CNN]
    B --> F[Retrieve training-pool clips similar to development failures]
    F --> M[Hashed training manifest]
    Q --> M
    M --> U[Matched-budget training and frozen evaluation]
    U --> R[Model registry + export validation]
    R --> N[PyTorch / ONNX Runtime / TensorRT]
    N --> A[Python and C++ inference clients]
    S --> A
    A --> L[Timestamped predictions, resource telemetry, confirmed failures]
    L --> F
```

The data path and serving path meet at versioned artifacts. A corpus worker owns a recording, decodes frames in presentation order and publishes a completion record after its arrays exist. The coordinator verifies cache entries, checks the complete input set, then publishes an immutable corpus generation. A serving client pins a registered model version at initialization. The real-time loop bounds queued windows and evicts stale work. Starting a new offline annotation job does not enqueue frames on the streaming client.

The inspection platform at commit `6e2c4c6` serves 300×300 PCB patches behind an attested upload workflow. P3 needs time-based inputs, paired research controls, numeric tensors and a C++ runtime. A sibling research repository preserves both interfaces. P3 reuses the inspection system's durable completion and immutable-result design and its distinction between operational latency and model quality. Small local transactions and content-addressed files fit this single-workstation deployment. The inspection platform's existing throughput numbers belong to its Node, BullMQ, Redis and MongoDB path.

The LLM serving project's pinned serving versions and the post-training project's frozen grouped evaluations informed the registry and study protocol. The software knowledge graph's provenance design informed source-to-prediction tracing. P3 runs independently of those applications. A future robot can supply timestamped RGB, calibration and observations using the sensor adapter, and consume structured predictions from the SDK.

## Interfaces and data handling

| Artifact | Identity and boundary |
|---|---|
| Corpus record | Original recording digest, stable publisher interval and source PTS. Split assignments belong to people across recordings. |
| Perception input | Eight RGB samples in presentation order at 64×64. Network input averages channels and scales to [0,1]. Output class order is handclapping, handwaving, walking. |
| VLM prediction | Versioned action/scene estimates and scores. Publisher labels are held separately for benchmark judgments. |
| Search export | Immutable manifest binds selection, split, input bytes, references and annotation version. |
| Training run | Frozen protocol, seed, acquisition IDs, dataset digest, checkpoint SHA-256 and independent test predictions. |
| Registered deployment | Immutable checkpoint, dataset manifest, study and optional validated ONNX artifact. SQLite transactions serialize promotion and rollback. |
| Stream event | Model version, backend, precision, window times, source SHA-256, prediction and elapsed time. |

The local viewer binds to loopback. It opens media by registered clip ID. Browser exports require a same-origin JSON request and preserve the original split. Store raw recordings, downloaded weights, sensor observations and credentials outside Git. The Git release includes small trained models and source references for a non-commercial research demonstration. A user can remove local downloaded data and derived artifacts under the project's `work/` directory according to their retention needs.
