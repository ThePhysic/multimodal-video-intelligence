# Failure-driven curation and training efficiency

The seed classifier mistook hand-waving for clapping in 17 development clips. Each became a visual query against a pool from four different training actors. Nearest-neighbor similarity between normalized CNN features, uncertainty within the confused class pair, and total probability of that pair ranked the candidates. Each update arm acquired 48 publisher-labeled clips and continued from the same checkpoint. The targeted arm acquired 26 clapping, 20 waving and two walking examples. Random selection acquired 16, 12 and 20, respectively.

![Frozen test accuracy, hand-waving recall and repeated training throughput](perception/study.png)

| Training data | Clips | Correct / 432 | Accuracy | Waving recall / 144 |
|---|---:|---:|---:|---:|
| Four seed actors | 186 | 366 | 84.7% | 88 / 144 |
| Seed plus random | 234 | 380 | 88.0% | 117 / 144 |
| Seed plus targeted | 234 | 395 | 91.4% | 116 / 144 |

Against random selection, targeted curation improved overall accuracy by **3.47 percentage points** with a paired actor-bootstrap 95% interval of **0.46 to 6.94**. Waving recall changed by **−0.69 points**, with an interval of **−7.64 to 4.17**. The largest difference between the two updated models was on clapping, where targeted training recovered 16 more clips. Both models improved recall of waving over the seed model. These intervals resample the nine test actors and condition on one training seed and one random acquisition draw. Repeated selections and new environments would be needed to estimate acquisition-policy variance and generalization.

The baseline used 20 epochs of AdamW. Both continuations used 12 epochs, a fresh optimizer, learning rate .002, batch size 32 and identical example counts. Each processed 2,808 training examples. The baseline and updates use the same architecture, clip representation and label set. The full protocol was committed before training. [Configuration](../configs/perception.json) · [Confusion matrices and acquisition IDs](perception/study.json) · [Per-clip predictions](perception/test_predictions.json)

## Input pipeline experiment

Six runs alternated on-demand disk reads and preloading the 186-clip seed split into host memory. Each run trained three epochs from the same initialization. All six attained 71.35% development accuracy and identical epoch losses. Including setup, median throughput rose from **61.25 to 98.17 samples/s** using an extra **17.44 MiB** of host tensor storage. The cache amortizes repeated small reads from the WSL-mounted Windows filesystem. Loading a larger-than-memory split or storing the same arrays on a Linux-native volume would change this trade-off. Measurements used a warm OS environment without forcing a cold page cache. [Run timings, loss curves and peak GPU allocations](perception/training-efficiency.json)

## Reproduce

Current runs verify the clip tensors against the catalog before using them. The loader benchmark takes a verified temporary copy of the training tensors on the work filesystem before starting the timers. The six published measurements used the original clip paths on that same filesystem.

```bash
python -m p3 study --device cuda
python -m p3 training-efficiency --device cuda
python scripts/perception_figures.py
```
