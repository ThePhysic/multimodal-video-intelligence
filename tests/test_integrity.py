import gzip
import hashlib
import io
import json
import shutil
import threading
from fractions import Fraction
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import av
import numpy as np
import onnx
import pytest

from p3.artifacts import exclusive_text_output, file_digest, read_rows, write_json
from p3.monitor import reconcile, replay_split
from p3.registry import Registry
from p3.release import register
from p3.viewer import clip_mp4


REFERENCE = Path(__file__).resolve().parents[1] / "release/kth-v1"


def test_incomplete_and_arm_swapped_release(tmp_path):
    release = tmp_path / "release/kth-v1"
    shutil.copytree(REFERENCE, release)
    inventory = release / "checksums.json"
    checks = json.loads(inventory.read_bytes())
    write_json(inventory, {})
    with pytest.raises(ValueError, match="inventory"):
        register(tmp_path, "baseline")
    for suffix in (".pt", ".json.gz"):
        name = "baseline" + suffix
        content = (release / ("random" + suffix)).read_bytes()
        (release / name).write_bytes(content)
        checks[name] = hashlib.sha256(content).hexdigest()
    write_json(inventory, checks)
    with pytest.raises(ValueError, match="baseline arm"):
        register(tmp_path, "baseline")


def test_registry_checks_the_serving_batch_contract(tmp_path):
    study, manifest = tmp_path / "study.json", tmp_path / "manifest.json"
    study.write_bytes(gzip.decompress((REFERENCE / "study.json.gz").read_bytes()))
    manifest.write_bytes(gzip.decompress((REFERENCE / "targeted.json.gz").read_bytes()))
    model = onnx.load(REFERENCE / "targeted.onnx")
    for port in (model.graph.input[0], model.graph.output[0]):
        port.type.tensor_type.shape.dim[0].dim_value = 2
    wrong = tmp_path / "static.onnx"
    onnx.save(model, wrong)
    with pytest.raises(ValueError, match="incompatible ONNX interface"):
        Registry(tmp_path / "registry").register(
            REFERENCE / "targeted.pt", study, manifest, wrong
        )


def test_replay_recovers_and_reconciliation_verifies_clip_identity(tmp_path):
    pixels = tmp_path / "clip.npy"
    np.save(pixels, np.zeros((8, 64, 64, 3), np.uint8))
    rows = [
        dict(
            clip_id=str(i),
            recording_id="r",
            subject="p",
            split="dev",
            source_sha256="source",
            frames_sha256=file_digest(pixels),
            frames_path=pixels.name,
            label="walking",
            start_s=i,
            end_s=i + 1,
        )
        for i in range(17)
    ]
    catalog = tmp_path / "work/clips.jsonl"
    catalog.parent.mkdir()
    catalog.write_text("".join(json.dumps(row) + "\n" for row in rows))

    class Stub:
        fail = True

        def predict_batch(self, batch):
            if len(batch) == 1 and self.fail:
                raise RuntimeError("interrupted last batch")
            return [{"model_version": "v1", "label": "walking"} for _ in batch]

    sdk = Stub()
    output = tmp_path / "observations/log.jsonl"
    with pytest.raises(RuntimeError, match="interrupted"):
        replay_split(sdk, tmp_path, "dev", output)
    assert list(output.parent.iterdir()) == []
    sdk.fail = False
    replay_split(sdk, tmp_path, "dev", output)
    assert reconcile(tmp_path, output)["evaluated"] == 17
    observations = read_rows(output)
    observations[0]["end_s"] += 1
    output.write_text("".join(json.dumps(r) + "\n" for r in observations))
    with pytest.raises(ValueError, match="disagree"):
        reconcile(tmp_path, output)
    np.save(pixels, np.ones((8, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="changed"):
        replay_split(sdk, tmp_path, "dev", output.with_name("changed.jsonl"))
    with pytest.raises(FileExistsError):
        replay_split(sdk, tmp_path, "dev", output)


def test_concurrent_publication_keeps_first_complete_result(tmp_path):
    target = tmp_path / "observations.jsonl"
    with pytest.raises(FileExistsError):
        with exclusive_text_output(target) as slow:
            slow.write("slow")
            with exclusive_text_output(target) as fast:
                fast.write("fast")
    assert target.read_text() == "fast"
    assert list(tmp_path.iterdir()) == [target]


def test_video_preview_preserves_irregular_pts_and_checks_source(tmp_path):
    source = tmp_path / "variable.mkv"
    clock = Fraction(1, 1000)
    with av.open(str(source), "w") as out:
        enc = out.add_stream("ffv1", rate=25)
        enc.width = enc.height = 32
        enc.pix_fmt = "yuv420p"
        enc.codec_context.time_base = clock
        for pts in (100, 140, 250, 270, 400):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), pts % 256, np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = pts, clock
            for packet in enc.encode(frame):
                out.mux(packet)
        for packet in enc.encode():
            out.mux(packet)
    row = dict(
        source_path=source.name,
        source_sha256=file_digest(source),
        start_s=0.14,
        end_s=0.4,
    )
    with av.open(io.BytesIO(clip_mp4(tmp_path, row))) as preview:
        video = preview.streams.video[0]
        assert [f.pts * f.time_base for f in preview.decode(video)] == [
            0,
            110 * clock,
            130 * clock,
        ]
        assert video.duration * video.time_base == 260 * clock
    with pytest.raises(ValueError, match="changed"):
        clip_mp4(tmp_path, {**row, "source_sha256": "stale"})


def test_viewer_only_exports_clips_returned_by_the_recorded_search(
    tmp_path, monkeypatch
):
    from p3 import viewer

    catalog = tmp_path / "work/clips.jsonl"
    catalog.parent.mkdir()
    rows = []
    for name in ("a", "b"):
        frames = tmp_path / f"{name}.npy"
        np.save(frames, np.zeros((8, 64, 64, 3), np.uint8))
        rows.append(
            dict(
                clip_id=name,
                frames_path=frames.name,
                frames_sha256=file_digest(frames),
                label="walking",
                frame_range=[1, 8],
                split="train",
                subject="actor",
                recording_id="rec",
            )
        )
    catalog.write_text("".join(json.dumps(r) + "\n" for r in rows))

    class Index:
        def __init__(self, path):
            self.meta = {"manifest_sha256": file_digest(catalog)}
            self.rows = [{"clip_id": "a", "annotation_version": "v1"}]

        def search(self, query, **params):
            return self.rows if query == "walking" else []

    monkeypatch.setattr(viewer, "SearchIndex", Index)
    study = tmp_path / "reports/perception/study.json"
    write_json(study, {"source_manifest_sha256": file_digest(catalog)})
    write_json(study.with_name("test_predictions.json"), [])
    with viewer.make_server(tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            assert (
                json.load(urlopen(base + "/api/search?q=walking"))[0]["clip_id"] == "a"
            )

            def export(clip):
                payload = json.dumps(
                    {"search": {"q": "walking"}, "ids": [clip]}
                ).encode()
                return urlopen(
                    Request(
                        base + "/api/export",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                )

            with pytest.raises(HTTPError) as error:
                export("b")
            assert error.value.code == 400
            with export("a") as response:
                assert json.load(response)["clips"] == 1
        finally:
            server.shutdown()
            thread.join()
    write_json(study, {"source_manifest_sha256": "stale"})
    with pytest.raises(ValueError, match="different catalogs"):
        viewer.make_server(tmp_path, 0)
