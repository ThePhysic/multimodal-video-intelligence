# Technical report

## Question and experimental design

Can a researcher identify a recurring perception error in recordings, acquire better training data under a fixed labeling budget, and make the updated model cheaper to execute? The study tests each step on one three-class KTH action classifier. A second public recording from an indoor mobile robot exercises synchronization and deployment under a different camera workload. [Recorded walkthrough](../docs/walkthrough.md)

The study froze test actors before failure selection. The VLM study reserved separate actor groups for fitting the teacher, obtaining student targets, tuning acceptance thresholds and final evaluation. Search relevance comes from publisher action and scenario labels. The perception experiment uses only development errors to select query clips. The timed backend study reuses the resulting targeted checkpoint and identical RGB inputs. [Preregistered curation design](../docs/study-design.md) · [Data and license details](../docs/dataset-card.md)

## Data and visual understanding

The pipeline decoded 162,140 frames across 299 recordings. Four local Daft worker processes produced the same interval and pixel hashes as the serial baseline and increased median throughput by 4.31×. Reopening a completed generation verifies the original recording bytes and all sampled frames. In the robot recording, 393 RGB frames had no depth observation within the configured 20 ms tolerance. The runtime retains these gaps. [Processing and synchronization](corpus.md)

Adapting a CLIP-based eight-frame representation increased held-out action accuracy from 60.2% for mean-frame zero shot to 85.0%. A distilled TinyCLIP model reached 84.3% at about half the measured annotation wall time. Replacing all eight observations by the middle frame reduced adapted teacher accuracy to 33.6%. This ablation shows that multiple observations matter for these particular prompts and videos. Seven-query mean AP was 0.788 for semantic ranking, 0.789 for structured ranking and 0.792 for their combination. Rankings vary considerably across individual queries. [Annotation quality, economics and retrieval](vision.md)

## Downstream effect of curation

Given a budget of 48 additional labeled clips, targeted selection raised overall accuracy from the seed model's 84.7% to 91.4%. Random selection reached 88.0%. The targeted-minus-random paired 95% actor-bootstrap interval was +0.46 to +6.94 percentage points overall. For waving recall the corresponding interval was −7.64 to +4.17 points. The evidence supports an overall benefit on this draw, with comparable performance on the original failure class. [Training study and error analysis](perception.md)

The development replay joined deployed predictions to publisher labels, reproduced the 17 query failures, and exercised model promotion and rollback. The flagship query returned an indoor waving example at rank four and verified every training clip against the manifest carried by the registered deployment. A separate 24-clip hybrid export was trained, exported and evaluated through the same public interfaces. [Flagship reproduction](deployment/flagship.json) · [Registry lifecycle](deployment/lifecycle.json) · [Search-to-training run](deployment/search-to-training.json)

## Execution and efficiency

At batch 16, the timed TensorRT FP16 engine processed 2.12× as many normalized clips per second as PyTorch FP32. At batch one, ONNX Runtime CPU had the lowest median host-input-to-host-output latency. FP32 ONNX Runtime and TensorRT preserved all 432 test decisions. The original FP16 engine changed one waving prediction. A separate FP16 build preserved that prediction under the same model, hardware and build settings. [Frozen predictions and engine identities](acceleration/backend-quality.json)

On the GPU, converting packed uint8 RGB, reducing the channels and normalizing in a single CUDA kernel lowered measured preprocessing time. The packed four-pixel variant performed best at batch 16, and the scalar variant was faster at batch one. Reopening original AVI recordings and decoding the demanded source interval consumed most of the end-to-end time. A faster preprocessing kernel alone made no statistically resolved difference to that path. [Backend timings, CUDA engineering, traces and original-video replay](acceleration/README.md)

Under identical mini-batches and optimization settings, preloading the 186 training windows raised median setup-inclusive throughput by 60%. All six training-efficiency trials reached the same validation result. For warmed inference under a 30-second workload, the accelerated path used 12.01 mJ of GPU board energy per clip compared with 22.22 mJ for the PyTorch path. These are GPU board measurements from this workstation. [Training efficiency](perception/training-efficiency.json) · [GPU resource study](acceleration/sustained.json)

## Deployment and limits

### Independent replay checks

A replay from the released checkpoints verified the bytes of all 1,194 clip tensors. Actor, recording, source video and tensor identities were disjoint across the training, development and frozen test splits. CPU inference reproduced all 432 recorded class decisions for each of the three models. The baseline, random-acquisition and targeted-acquisition models classified 366, 380 and 395 clips correctly. Recomputing the paired actor bootstrap reproduced the reported intervals.

Recomputing acquisition from the baseline recovered the same 17 development queries and the same ordered list of 48 training clips on CPU and GPU. The RTX 4060 reproduced the original acquisition scores exactly. The largest absolute score difference on CPU was 0.000845. All seven labeled retrieval queries reproduced their recorded ranking metrics in semantic, structured and hybrid search. [Perception study](perception.md) · [Retrieval evaluation](vision.md)

### Operating conditions

The sustained stream uses original robot RGB timestamps rounded to the nearest millisecond and reports latency from the final frame's scheduled presentation to a prediction. Each prediction also requires the preceding observation window. A bounded queue evicts stale windows under overload. Physical embedded deployment remains unvalidated. [Deployment and telemetry](deployment.md)

The primary findings apply to a single workstation, one action dataset, nine held-out actors, one curation seed and a small retrieval benchmark. The robot sequence lacks independent action labels, so its results measure serving behavior. The WSL host could run GPU reference and guard-region tests plus host address sanitizers, while its WDDM debugger configuration prevented device-side Compute Sanitizer instrumentation. The implementation and source evidence include these limits alongside the positive results. [Native validation](acceleration/README.md) · [Reproduction instructions](../docs/reproduce.md)
