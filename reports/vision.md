# Visual annotation, adaptation and retrieval

The corpus supplied 378 training, 384 development and 432 test clips. The split holds out entire actors. The annotation study uses five text prompts for action and setting.

![Held-out action accuracy and wall time for two annotation models](vision-quality-cost.svg)

| Encoder | Clip representation | Action accuracy (95% actor bootstrap) | Action macro F1 | Setting accuracy |
| --- | --- | ---: | ---: | ---: |
| CLIP | Middle frame | 59.7% (56.5%–63.0%) | 0.487 | 85.2% |
| CLIP | Frame mean | 60.2% (56.7%–63.4%) | 0.485 | 86.1% |
| CLIP | Adapted, repeated middle frame | 33.6% (33.3%–34.0%) | 0.172 | 100.0% |
| CLIP | Adapted, eight frames | 85.0% (80.3%–89.4%) | 0.849 | 100.0% |
| TinyCLIP | Middle frame | 53.9% (48.1%–58.8%) | 0.442 | 99.1% |
| TinyCLIP | Frame mean | 38.0% (34.5%–41.2%) | 0.252 | 100.0% |
| TinyCLIP | Adapted, repeated middle frame | 36.8% (34.5%–40.0%) | 0.238 | 100.0% |
| TinyCLIP | Adapted, eight frames | 84.3% (79.4%–89.1%) | 0.841 | 100.0% |

The teacher trained its 32,784-parameter adapter on 4 actors. It generated independent soft targets on a further 4 training actors. The development-selected action and setting thresholds were 0.45 and 0.45. 186 of 186 candidate clips passed both thresholds. An audit against training-actor publisher labels found 88.7% action and 100.0% setting agreement in accepted clips.

## Annotation cost

The NVIDIA GeForce RTX 4060 Laptop GPU ran both encoders on the same clip sample after warm-up. The measured boundary begins at the cached RGB array and ends at taxonomy probabilities. Wall time includes file access, preprocessing, device transfers and adapter execution.

| Model | Encoder parameters | Timed clips | Median wall seconds/video hour | Peak PyTorch device allocation |
| --- | ---: | ---: | ---: | ---: |
| CLIP | 151,277,313 | 32 | 19.93 | 754 MiB |
| TinyCLIP | 23,446,017 | 32 | 9.64 | 265 MiB |

## Retrieval on held-out clips

The seven queries have relevance judgments derived from the publisher's action and scenario labels. Structured matching uses predicted tags. AP uses every relevant clip in the denominator. Each cell gives average precision and precision at five.

| Query | Relevant | Semantic | Structured | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| someone walking | 144 | 0.997 / 1.00 | 0.971 / 1.00 | 0.992 / 1.00 |
| a person putting their hands together repeatedly | 144 | 0.779 / 1.00 | 0.577 / 0.80 | 0.659 / 1.00 |
| someone waving their arms | 144 | 0.663 / 0.40 | 0.643 / 1.00 | 0.588 / 0.40 |
| a person in a room | 108 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 |
| a person walking outdoors | 108 | 0.997 / 1.00 | 0.962 / 1.00 | 0.990 / 1.00 |
| someone repeatedly waving inside a room | 36 | 0.353 / 0.00 | 0.728 / 0.80 | 0.608 / 0.60 |
| someone clapping inside a room | 36 | 0.725 / 1.00 | 0.640 / 0.80 | 0.710 / 1.00 |

Mean AP across these queries was 0.788 for semantic search, 0.789 for structured search and 0.792 for hybrid search.

The small vocabulary, staged human activities and shared actor backgrounds limit generalization. An actor-resampled accuracy interval describes uncertainty across the test cohort. These observations do not establish accuracy on deployment camera feeds.

Index generation `ddb193c44e0917e00b6048687905722568646b4a82199115480eca9aec18d60e`. [Machine-readable results](vision-results.json) · [Model revisions, study protocol and reproduction](../docs/annotation.md)
