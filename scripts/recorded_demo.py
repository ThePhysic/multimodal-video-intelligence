"""Build the static walkthrough from an explicit subset of the recorded evidence."""

import argparse
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/ThePhysic/multimodal-video-intelligence"


def read(name):
    return json.loads((ROOT / "reports" / name).read_bytes())


def render():
    flagship = read("deployment/flagship.json")
    lifecycle = read("deployment/lifecycle.json")
    study = read("perception/study.json")
    versions = [flagship[k] for k in ("baseline_prediction", "updated_prediction")]
    stream_rows = []
    for label, name in [
        ("PyTorch FP32", "torch-fp32"),
        ("TensorRT FP16", "tensorrt-fp16"),
    ]:
        run = read(f"deployment/stream-{name}.json")
        timing = run["stream"]
        stream_rows.append(
            f'<tr><th scope="row">{label}</th><td>{timing["processed_windows"]:,}</td>'
            f"<td>{timing['dropped_windows']}</td><td>{timing['latency_ms']['p99']:.1f} ms</td>"
            f"<td>{timing['deadline_misses']}</td>"
            f"<td>{run['telemetry']['gpu_j_per_prediction_estimate']:.3f} J</td></tr>"
        )
    trace_rows = []
    for name, value in [
        ("Annotation generation", flagship["retrieved"]["annotation_version"]),
        ("Source video SHA-256", flagship["source"]["source_sha256"]),
        ("Training manifest", flagship["dataset_sha256_reproduced"]),
        ("Initial deployment", versions[0]["model_version"]),
        ("Updated deployment", versions[1]["model_version"]),
    ]:
        trace_rows.append(f"<dt>{name}</dt><dd><code>{escape(value)}</code></dd>")
    frozen = study["split_counts"]["test"]
    target, random = (study["models"][k]["accuracy"] for k in ("targeted", "random"))
    interval = study["targeted_minus"]["random"]["overall"]["subject_bootstrap_95"]
    begin, end = (flagship["source"][name] for name in ("start_s", "end_s"))
    query = escape(flagship["semantic_query"])
    source = escape(flagship["source"]["recording_id"])
    probabilities = [v["confidence"] for v in versions]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="A recorded walkthrough from video retrieval to an evaluated GPU deployment.">
  <title>Failure to deployment · Multimodal Video Intelligence</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header class="mast">
    <div class="wrap mast-layout">
      <a class="wordmark" href="{REPO}">Multimodal Video Intelligence</a>
      <a href="{REPO}/blob/main/docs/reproduce.md">Reproduce locally ↗</a>
    </div>
  </header>
  <main>
    <section class="hero">
      <div class="wrap">
        <p class="eyebrow">Recorded research walkthrough</p>
        <h1>From a missed action<br>to a deployed model</h1>
        <p class="intro">Follow a real retrieval result through failure review, matched-budget dataset
          acquisition, frozen evaluation, and a monitored GPU rollout.</p>
        <nav aria-label="Walkthrough">
          <a href="#discover">Discover</a><a href="#train">Curate and train</a><a href="#deploy">Deploy</a>
        </nav>
      </div>
    </section>
    <div class="wrap">
      <section id="discover">
        <p class="eyebrow">Discovery</p>
        <h2>Find the failure in context</h2>
        <p>The query <strong>“{query}”</strong> in the development split returns
          <code>{source}</code> at rank <strong>{flagship["rank_among_development_clips"]}</strong>.
          The selected interval spans {begin:.2f}–{end:.2f} s. The publisher labels it as hand waving.</p>
        <div class="predictions">
          <div><span>Baseline · PyTorch</span><strong>Hand clapping</strong><span>{probabilities[0]:.1%} model score</span></div>
          <div><span>Updated · ONNX Runtime</span><strong>Hand waving</strong><span>{probabilities[1]:.1%} model score</span></div>
        </div>
        <figure>
          <img src="assets/explorer-search.png" alt="Local explorer showing the real development query, ranked hits, source timestamp and both predictions." width="1280" height="950">
          <figcaption>Actual Chromium capture. Source playback is hidden in the capture.
            <a href="{REPO}/blob/main/docs/reproduce.md#replay-the-flagship-workflow">Replay the original interval locally.</a>
          </figcaption>
        </figure>
      </section>
      <section id="train">
        <p class="eyebrow">Dataset and model</p>
        <h2>Acquire examples from separate training actors</h2>
        <p>The browser can export reviewed clips as a versioned manifest. The study used
          {len(lifecycle["verified_development_queries"])} confirmed development failures as queries
          against the training pool. Each update used {flagship["newly_acquired"]} additional labels.
          The deployed manifest contains {flagship["training_examples"]} clips and excludes the observed actor.</p>
        <figure>
          <img src="assets/explorer-export.png" alt="Local explorer with Development failures enabled and a confirmed export of one selected development clip." width="1280" height="950" loading="lazy">
          <figcaption>The reviewed development export reproduces the search selection. The training manifest comes from the separate acquisition experiment.</figcaption>
        </figure>
        <p>Targeted training scored <strong>{round(target * frozen)}/{frozen}</strong> correct versus
          <strong>{round(random * frozen)}/{frozen}</strong> with random selection.
          The paired 95% actor-bootstrap interval for the overall difference is
          {100 * interval[0]:+.2f} to {100 * interval[1]:+.2f} percentage points.
          Random selection recovered one more waving clip.</p>
        <details><summary>Inspect data and model identities</summary><dl>{"".join(trace_rows)}</dl></details>
        <p><a href="{REPO}/blob/main/reports/perception.md">Read the controlled training study ↗</a></p>
      </section>
      <section id="deploy">
        <p class="eyebrow">Execution and monitoring</p>
        <h2>Validate the model in a timed stream</h2>
        <p>The ONNX export was checked against PyTorch. Native C++ inference uses ONNX Runtime.
          The Python runtime also serves TensorRT with fused CUDA preprocessing and logs each processed window.
          The registry exercised promotion and rollback on held-back development observations.</p>
        <figure>
          <img src="assets/inference.png" alt="Four measured panels for backend throughput, batch-one latency, GPU preprocessing and decode-to-result latency." loading="lazy">
          <figcaption>TensorRT led at batch 16. ONNX Runtime CPU had the lowest batch-one median. Decode and resize dominated the original-video path.
            <a href="{REPO}/blob/main/reports/acceleration/README.md">See results and profiler evidence.</a>
          </figcaption>
        </figure>
        <h3>Timestamp-paced TUM robot replay</h3>
        <div class="table-scroll" tabindex="0" role="region" aria-label="Paced replay results">
          <table>
            <thead><tr><th scope="col">Backend</th><th scope="col">Processed</th><th scope="col">Dropped</th>
            <th scope="col">P99</th><th scope="col">40 ms misses</th><th scope="col">Board energy / prediction</th></tr></thead>
            <tbody>{"".join(stream_rows)}</tbody>
          </table>
        </div>
        <p>Latency begins at the final frame's scheduled presentation. The replay evaluates serving behavior on the RTX 4060 Laptop GPU.
          The robot data supplies no reference KTH labels. Board telemetry includes idle and other GPU activity.</p>
        <figure>
          <img src="assets/learning-resources.png" alt="Frozen-test accuracy, paired actor-bootstrap effects, saturated GPU energy per clip, and paced robot replay board power over time." loading="lazy">
          <figcaption><a href="{REPO}/blob/main/reports/deployment.md">Inspect the recorded timing, telemetry and limitations.</a></figcaption>
        </figure>
      </section>
    </div>
  </main>
  <footer class="wrap">
    <p>Recorded evidence from project reports. Research media and base model weights are acquired locally.
      <a href="{REPO}/blob/main/NOTICE.md">Attribution and artifact terms</a> ·
      <a href="{REPO}/blob/main/reports/README.md">Technical report</a></p>
  </footer>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if the static page is out of date"
    )
    args = parser.parse_args()
    output = ROOT / "docs/demo/index.html"
    content = render().encode()
    if args.check:
        if output.read_bytes() != content:
            raise SystemExit(
                "Recorded demo differs from the committed evidence. Run scripts/recorded_demo.py."
            )
    else:
        output.write_bytes(content)


if __name__ == "__main__":
    main()
