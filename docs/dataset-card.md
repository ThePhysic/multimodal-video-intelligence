# Dataset card

## KTH Actions

The perception workload uses the walking, hand-waving and hand-clapping classes from Christian Schuldt, Ivan Laptev and Barbara Caputo, *Recognizing Human Actions: A Local SVM Approach*, ICPR 2004. KTH allows non-commercial use and asks users to cite the paper. Download the original archives locally. Raw recordings, derived frames and video previews remain in the local artifact store. The manifest carries source digests so another researcher can reconstruct the inputs from the publisher. [KTH Actions](https://www.csc.kth.se/cvap/actions/)

These are scripted movements of individual people recorded with a fixed camera. Scenario 4 is indoors. Scenarios 1–3 are outdoors, with scale variation in scenario 2 and clothing variation in scenario 3. The action and scenario fields come from KTH's recording and segment annotations. They can be used to judge retrieval and classification independently of the models. Arbitrary object presence, physical obstacle risk, occlusion and robot navigation outcomes have no independent labels in this corpus.

The register uses every available recording of the three selected actions. KTH flags person 13's scenario-3 hand-clapping recording as missing. The frozen publisher split assigns eight people to training, eight to development and nine to test. Every segment from a person stays in the same split. The build also checks for shared recording IDs, identical source bytes and identical sampled clip bytes across splits. Individual frames and segments from the same person remain statistically dependent. [Publisher split and segment bounds](https://www.csc.kth.se/cvap/actions/00sequences.txt)

The decoder reads source presentation timestamps and translates KTH's one-based, inclusive frame bounds to half-open time ranges. It selects eight ordered frames uniformly across each interval, including the endpoints, resizes with bilinear interpolation, and stores 64 × 64 RGB bytes. Each row retains the original interval, the eight indices, the sample timestamps, the source and tensor SHA-256 digests, and the processing version. Intervals exceeding the decoded sequence appear in the exclusion log. Corrupt frames and missing or non-monotone presentation timestamps fail that recording. KTH supplies no depth, IMU or robot pose.

| Publisher label | Train | Development | Frozen test |
| --- | ---: | ---: | ---: |
| Hand clapping | 124 | 128 | 144 |
| Hand waving | 126 | 128 | 144 |
| Walking | 128 | 128 | 144 |

The measured register contains 299 recordings, 162,140 decoded frames and 1,194 clips, including 300 indoor clips. Source recordings span 1.802 hours and labeled intervals span 1.524 hours. All 1,194 sampled tensors have distinct SHA-256 digests. The content digest of the JSONL manifest is `00a35dec04555bdb5cdb4065dc51374818b38e4632d962ca5b6efc26069ec409` using PyAV 19.0.2 and NumPy 2.5.5.

## TUM RGB-D Pioneer 360

The second integration exercises sensor alignment on a Kinect mounted on a joystick-operated Pioneer robot turning indoors. RGB and depth are observed images. Motion capture supplies the reference trajectory. The adapter joins each RGB frame to the nearest available depth and motion-capture samples under a configurable tolerance, default 20 ms. Ties resolve to the earlier observation. Rows retain absolute RGB acquisition time, elapsed time and signed sensor offsets. A null field identifies an unmatched sensor. Offset bounds describe time alignment only. Multiple RGB frames may share a sensor observation. This recording is independent of the KTH action benchmark. [Pioneer sequences](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) · [Data format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

Attribution goes to J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. The publisher states CC BY 4.0 for benchmark data unless otherwise specified. The adapter derives a time-alignment index from the original recording. [TUM dataset, citation and license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

There are 1,225 RGB frames spanning 72.094 seconds between first and last RGB timestamps. At 20 ms tolerance, 832 RGB frames have depth matches and all 1,225 have pose matches. The median absolute offsets among matched frames are 0.027 ms for depth and 0.828 ms for motion capture. Three duplicate motion-capture timestamps have conflicting poses. The adapter excludes both observations at each timestamp and reports the exclusions. [Measured alignment results](https://github.com/ThePhysic/multimodal-video-intelligence/blob/main/reports/corpus-tum.json)

## Reproduce the corpora

From the repository root, run the following in the corpus environment. The research run used Python 3.12.16, PyAV 19.0.2, Daft 0.7.26, NumPy 2.5.5, PyArrow 25.0.1 and Pillow 13.0.0.

```bash
python -m p3.corpus acquire
python -m p3.corpus build --workers 4
python -m p3.corpus benchmark --workers 4 --repeats 3
python -m p3.data_tum --tolerance-ms 20
```

Acquisition verifies the downloaded files against SHA-256 pins measured from the publisher URLs. Rebuilding validates completed per-recording caches, resumes their missing or damaged outputs, and publishes the full clip register atomically. Immutable JSONL and Parquet manifests are in `work/manifests/`. The current manifest is `work/clips.jsonl`. Input checksums, split lists and data usage terms are in `configs/data-kth.json` and `configs/data-tum.json`. TUM's aligned index is in `work/tum-sensors.jsonl`.

## Data handling

Both integrations use published research recordings. The KTH subject code identifies the publisher's split group. The project uses this code to block leakage and to estimate uncertainty across people. Keep video files, derived RGB tensors and generated previews within the researcher's local cache. Shared manifests reference those local inputs and retain the publisher's usage conditions. Check the relevant source terms before sharing any media. Reconstructing or deleting a local corpus leaves the original publisher archive intact.
