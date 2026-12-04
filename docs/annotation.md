# Clip annotation and retrieval

The research question is whether a small visual encoder can recover KTH motion and setting labels cheaply enough for corpus annotation. Two frozen contrastive encoders map images and text into a shared space. Each scores five English prompts covering three actions and two settings. The annotation taxonomy, prompts, model revisions, query judgments and training hyperparameters live in [the study configuration](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/configs/vision.json).

The teacher is OpenAI CLIP ViT-B/32. The student uses the published TinyCLIP ViT-8M/16 image encoder and 3M text transformer. The study trains a new residual adapter for each model for closed-vocabulary annotation and open-text search. [OpenAI CLIP](https://github.com/openai/CLIP) · [TinyCLIP release and license](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)

## Reproduce

For immediate search after cloning, run `python -m p3.vision_release install`. This installs the released compact index and trained adapters. Its seven benchmark queries work offline with NumPy. Download the original recordings to play the returned intervals. [Release contents and terms](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/release/vision/README.md)

Run from the checkout after building the KTH clip manifest. A CUDA PyTorch installation accelerates feature extraction. The CPU path runs the same computation. The recorded Windows environment used Python 3.12, torch 2.7.1+cu126, torchvision 0.22.1+cu126, transformers 4.57.3, safetensors 0.7.0, Pillow 11.3.0 and NumPy 2.2.6. The first command checks the downloaded weights against the SHA-256 provided by each pinned release. All model and clip processing after that is local.

```sh
python scripts/vision_fetch.py
python -m p3.vision_study --device cuda --batch 6
python scripts/vision_report.py
python -c "from p3.vision import search; print(search('someone walking', scene='indoor', limit=2))"
```

Each RGB clip contains eight sampled frames from a publisher-annotated interval. The pipeline resizes each 64×64 RGB frame to the encoder's square input with bicubic antialiasing, normalizes using the checkpoint's statistics, and stores the unit image embedding. A clip vector uses the mean frame embedding plus a learned rank-16 residual computed from the mean, mean absolute frame-to-frame difference and signed first-to-last change. The frozen text encoder supplies normalized taxonomy and query vectors. Zero-shot middle-frame and pooled-frame baselines and a repeated-middle-frame adapter ablation measure how much the extra observations contribute.

The teacher fits both taxonomy axes on alternating members of a deterministic hash ordering of training actors. The remaining training actors supply pixels for distillation. On separate development actors, each taxonomy axis must meet a declared precision target over a minimum number of examples before its soft predictions can supply training targets. Accepted clips satisfy both confidence thresholds. The student learns the teacher distributions through temperature-scaled KL divergence. The script reports an audit of the accepted pseudo-labels against the publisher labels. Student optimization receives the teacher probabilities alone.

## Search and provenance

Filter by `recording_id` to scope a query to one source. `start_s` and `end_s` select clips that overlap the half-open query interval in recording-relative seconds. A clip ending exactly at the query start is excluded. `max_confidence` includes clips whose estimated action score is at or below the cutoff. For example, `index.search("someone walking", recording_id="person01_walking_d4", start_s=1.0, end_s=8.0, max_confidence=0.9)` combines text, time and uncertainty.

`p3.vision.SearchIndex` opens the generation named by `work/vision/index/CURRENT` and verifies its metadata, vectors, annotations and cached query embeddings. Hold this object across requests to reuse its local text encoder. `search()` supports a free-text query, predicted action and scene filters, corpus split, result limit and offset. Cached benchmark queries work with NumPy alone. New free text requires the teacher model. Results include source playback boundaries, predicted tags, raw softmax confidence, and annotation generation. Confidence is uncalibrated. Structured matches depend on learned annotations, so a relevant clip can be missed. KTH class names appear in the original filenames. Ranking uses embeddings and model predictions and breaks ties by SHA-256 of clip ID, preventing lexical class names from determining ordering.

The study resolves manifest clip paths against the checkout, or against the directory supplied with `--data-root`. It checks clip content hashes and split isolation before fitting. The released encoders verify their weights, tokenizer and configuration against their pinned revisions on load. Each cached frame embedding carries its input hash, model and runtime fingerprint, and output checksum. The first run with this cache format recomputes embeddings from the clips.

The index publishes a complete generation under `work/vision`. Each generation records the model revisions, taxonomy and configuration identifiers, corpus digest, source frame fingerprint, trained adapters and search artifacts. Rebuilt generations also record both encoder file fingerprints. The CLI returns the generation identifier for traceability.

Use `p3.vision_models.Annotator(role="student", device="cuda").predict(batch)` to apply the trained student to an additional batch of eight-frame 64×64 RGB clips. The teacher uses the same interface with `role="teacher"`. Each result identifies its model, taxonomy version, index generation, predictions and confidence. Plotting the saved measurements uses Matplotlib.

## Evaluation and boundaries

Every benchmark query has relevance criteria fixed in the configuration. KTH's publisher annotations supply independent judgments for action and scenario. Each search runs over held-out actors. Semantic ranking uses cosine similarity, structured-only search uses predicted predicates, and hybrid search applies those predicates before ranking by the text embedding. Average precision uses the entire relevant set. Precision at five counts any unfilled result slots as misses. Queries overlap in meaning and this small probe set supports descriptive comparisons. Multi-frame pooling and order-sensitive adapter features help determine whether the action can be inferred from this corpus. The three classes can also correlate with individual poses and background. The repeated-frame ablation quantifies that shortcut.

For annotation, confusion matrices and macro F1 accompany accuracy. Bootstrap intervals resample test actors with all their clips. The cost study warms both models, runs the same deterministic clip subset three times, and synchronizes GPU completion. Its wall time includes cached clip loading, resizing, host/device transfers, encoding, adapter inference and taxonomy scoring. Source video decoding, model loading and index writing are outside this boundary. GPU wall time per represented video hour is a hardware-specific resource measurement. KTH's short staged actions and grayscale imagery limit transfer to robot perception. The TUM robot recording serves the separate sensor integration demonstration.
