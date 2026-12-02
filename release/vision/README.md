# Released KTH annotation and retrieval artifacts

This release contains 1,194 clip embeddings, source references and time intervals, predicted action and setting, seven text-query embeddings, and two trained temporal adapters. The content-addressed generation records both upstream model revisions, the training configuration hash, the source manifest hash, and a digest for every binary artifact. The full-size pretrained checkpoints and original recordings are available separately from their publishers.

From the checkout, install the generation and run a cached query. Python 3.12 and NumPy suffice for this path.

```sh
python -m p3.vision_release install
python -c "from p3.vision import search; print(search('someone walking', scene='indoor', limit=3))"
```

If another complete generation is already active, installation preserves that selection. Add `--activate` to select this release. The command verifies both adapter hashes, vectors, annotations, and metadata before publishing. Existing sibling generations remain available.

For arbitrary English queries and raw-clip annotation, install the vision dependencies and fetch the base weights with `python scripts/vision_fetch.py`. This verifies the checkpoint revisions identified in `configs/vision.json`. Playback uses the KTH recordings under the relative paths returned by search. Run the corpus acquisition described in the [dataset card](../../docs/dataset-card.md) before replaying source clips.

The underlying KTH Action Database is available for non-commercial use with citation to Christian Schuldt, Ivan Laptev and Barbara Caputo, *Recognizing human actions: a local SVM approach*, ICPR 2004. Use these derived research artifacts under the source data restrictions. The trained adapters depend on OpenAI CLIP and TinyCLIP. The source model licenses and use limitations are recorded in the [annotation model card](../../docs/annotation-model-card.md). [KTH publisher](https://www.csc.kth.se/cvap/actions/) · [OpenAI CLIP](https://github.com/openai/CLIP) · [TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)
