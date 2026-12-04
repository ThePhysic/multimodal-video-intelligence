# KTH clip annotation models

These two models estimate one staged activity and one setting from eight sampled RGB frames. They support clip search and inspection in the KTH action corpus. Inputs use `uint8` RGB with shape `(batch, 8, 64, 64, 3)`. Outputs contain action and setting predictions, closed-vocabulary softmax scores and an artifact generation. Scores can be high on incorrect labels.

| Property | Teacher | Student |
| --- | --- | --- |
| Base | OpenAI CLIP ViT-B/32 | TinyCLIP ViT-8M/16, Text-3M |
| Base parameters | 151,277,313 | 23,446,017 |
| Trainable parameters | 32,784 | 32,784 |
| Training signal | Publisher actions and settings on four training actors | Filtered teacher distributions on four other training actors |
| Frozen test action accuracy | 367/432 (85.0%) | 364/432 (84.3%) |
| Frozen test scene accuracy | 432/432 | 432/432 |

The taxonomy contains hand clapping, hand waving and walking. The setting is indoor or outdoor. The training used frozen frame and text encoders with a learned low-rank residual on pooled and differenced frame embeddings. Each action had 144 test clips. The teacher confused 36 waving clips with clapping and 26 clapping clips with waving. Those two errors accounted for 62 of its 65 action mistakes. The student confused 44 waving clips with clapping and 20 clapping clips with waving. On nine test actors, actor-bootstrap accuracy intervals overlap widely.

The teacher's open-text retrieval returned zero relevant clips in the first five positions for the query “someone repeatedly waving inside a room.” Applying predicted action and setting filters raised precision at five to 0.60 for that query. The 100% setting accuracy applies to KTH's controlled scenarios. A different set of rooms or cameras requires fresh evaluation.

For a replayable calibration failure, load `person01_handclapping_d1_0001_0102` from the development split and submit its eight frames through both annotators. At generation `ddb193c44e09`, the teacher predicted waving with score 0.986 and the student predicted waving with score 0.960. The publisher labels this interval as clapping. Both development-selected thresholds accepted every clip in the separate pseudo-label pool, including incorrect action predictions.

The repository stores immutable Hub revisions in the model configuration and ships both trained adapters in the compact index release. The upstream checkpoints download into local artifact storage. TinyCLIP's publisher identifies its release as MIT. OpenAI publishes CLIP with an MIT license and a model card describing its intended research use. Training data is available for non-commercial use with attribution under the KTH publisher's terms. Keep the training-data restrictions with any export. [Model configuration](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/configs/vision.json) · [Index and adapter release](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/release/vision/README.md) · [OpenAI CLIP](https://github.com/openai/CLIP) · [TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) · [KTH Action Database](https://www.csc.kth.se/cvap/actions/)

The full study records the actor-disjoint split, annotation cost, selection thresholds, single-frame ablations, confusion matrices and query-level results. [Study protocol](annotation.md) · [Research report](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/vision.md)
