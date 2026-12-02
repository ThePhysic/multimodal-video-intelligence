# Video processing and sensor alignment

## Workload

All runs start from the same 299 local KTH AVI recordings and publisher interval file. Each recording is read sequentially in presentation order. PyAV opens a single-threaded decoder, examines every frame, and converts only the selected samples to 64 × 64 RGB. Each labeled interval yields a NumPy tensor with eight frames. The source media spans 1.802 hours. A successful pass emits 1,194 tensors from 162,140 decoded source frames. [Dataset card](../docs/dataset-card.md)

The serial baseline processes one recording at a time. The local Daft runner receives 16 Arrow partitions and schedules a pool of four process actors, each requesting one CPU. The coordinator receives metadata and digests while the actors write tensors to local storage. Per-recording monotonic start and stop times count simultaneously active decoders. This experiment used one machine.

An actor retains one float timestamp per decoded frame and pixel arrays only for requested samples in its current recording. Memory therefore scales with recording length and selected intervals. The study uses short recordings with a small number of publisher segments; unsegmented, many-hour streams would need a chunked reader.

## Measurement

| Execution | Wall seconds across three repeats | Median source video h / wall h | Peak active decoders |
| --- | --- | ---: | ---: |
| Serial PyAV | 112.21, 143.69, 132.28 | 49.03 | 1 |
| Daft with four process actors | 30.68, 30.95, 28.47 | 211.39 | 4 |

![Matched corpus rebuild throughput](corpus-throughput.svg)

The median full rebuild fell from 132.28 to 30.68 seconds. Across the three serial runs, durable materialization consumed 56.3–70.5 worker-seconds and decoding plus resizing consumed 43.1–57.5. Source hashing added another 12.6–15.5. Four actors overlapped these costs across independent recordings. Their summed worker times were 41.4–44.5 seconds for materialization and 45.4–51.4 for decode plus resize. Process startup and coordination are included in Daft wall time. The 4.31× ratio of median wall times includes host and filesystem variation. These measurements support the scheduling choice on this host; they do not establish scaling efficiency on other machines. [Raw repeat and stage measurements](corpus-benchmark.json)

Each timed pass includes source hashing, decoding, resizing, tensor serialization, durable file writes, recording metadata assembly and split validation. The Daft runs also include query planning, actor startup and row collection. Acquisition, archive extraction, final JSONL/Parquet publication and the post-pass checksum comparison fall outside this boundary. Throughput divides *entire source duration* by wall time. Stage totals sum worker wall seconds and can exceed wall time when multiple workers run.

The host has an AMD Ryzen 9 7940HS, eight physical cores and sixteen logical CPUs. Python runs under WSL2 Ubuntu on the Windows workstation. Inputs and the dedicated benchmark scratch directory reside on the Windows volume mounted in WSL. Application cache reads are disabled for all six timed rebuilds. The OS file cache is left unmanaged. The corpora had already been extracted and read. Serial and Daft execution order alternates across three repetitions. No GPU model runs inside this workload. A separate vision feature extraction job used the same workstation GPU during part of the experiment. Host CPU, storage and background activity can still affect the measured timings.

## Repeatability and recovery

Run `python -m p3.corpus benchmark --workers 4 --repeats 3` from the repository root after acquisition. The script reconstructs the same tensors under a dedicated scratch directory and compares complete JSONL-manifest digests for every pass, including source and tensor checksums. A final resume reads and validates cached tensors. Damaged tensors or completion records trigger recomputation of their recording. Publication replaces the current catalog pointer only after all rows pass validation. The process-termination test kills a fixture worker after the first tensor is durable, checks that the partial recording is invisible through the catalog, and exercises recovery. [Recovery and timing tests](../tests/test_corpus.py)

All six rebuilds reproduced the same manifest. The final resume verified 299 cached recordings in 9.52 seconds. It read the source and tensor bytes for checksum validation and reused the decoded frames. To regenerate the figure from the raw measurements, run `python scripts/data_plot.py` with Matplotlib 3.10.5.

## Indoor robot observations

The separate Pioneer RGB-D recording demonstrates synchronization on observations with independently sampled clocks. At the 20 ms matching tolerance, 393 of 1,225 RGB timestamps have no depth match. The aligned output explicitly records those gaps. Three duplicated source motion-capture timestamps contain conflicting poses. All six conflicting samples are excluded, and every RGB frame still has an unambiguous motion-capture match. The report records the source digest, dimensions, depth representation, timestamp rule and exclusion list. [Alignment measurements](corpus-tum.json)
