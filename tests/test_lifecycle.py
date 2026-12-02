import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from p3.artifacts import digest, file_digest, scoped, write_json
from p3.curation import check_splits, export_dataset, open_dataset
from p3.monitor import compare_distributions, reconcile
from p3.perception import ARCHITECTURE, CLASSES, TemporalCNN, preprocess
from p3.registry import Registry
from p3.sdk import Perception
from p3.stream import replay
from p3.study import retrieve_failures


def fixture_model(root, name):
    path = root / "clip.npy"
    np.save(path, np.zeros((8, 64, 64, 3), np.uint8))
    row = {"clip_id":"a", "subject":"p1", "recording_id":"a", "split":"train", "frames_path":"clip.npy",
           "label":"walking", "source_sha256":"abc", "frames_sha256":file_digest(path)}
    manifest = export_dataset(root, [row], {"method":"fixture"})
    ckpt = root / (name + ".pt")
    torch.save({"classes": list(CLASSES), "architecture":ARCHITECTURE, "training_arm":name,
                "dataset_digest":manifest.stem, "protocol_digest":digest({}), "state_dict":TemporalCNN().state_dict()},ckpt)
    report = root / (name + ".json")
    write_json(report, {"checkpoints":{name:file_digest(ckpt)}, "manifests":{name:manifest.stem},
                        "models":{name:{}}, "protocol":{}})
    return ckpt, report, manifest


def test_manifest_registry_promotion_and_rollback(tmp_path):
    reg = Registry(tmp_path / "registry")
    args = fixture_model(tmp_path, "baseline")
    baseline = reg.register(*args)
    updated = reg.register(*fixture_model(tmp_path, "targeted"))
    with pytest.raises(LookupError):
        reg.promote()
    reg.promote(baseline)
    reg.promote(updated)
    loaded = Perception(reg)
    assert reg.promote() == baseline
    # Existing client remains pinned across a concurrent rollback.
    assert loaded.predict(np.zeros((8,64,64,3), np.uint8))["model_version"] == updated
    reg.verified(reg.get(updated)["checkpoint"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        reg.promote(updated)
    assert reg.get()["version"] == baseline
    (tmp_path / "clip.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        open_dataset(tmp_path, args[-1])


def test_leakage_and_pixel_contract(tmp_path):
    row = {"clip_id":"x", "recording_id":"r", "subject":"p", "split":"train"}
    with pytest.raises(ValueError, match="leakage"):
        check_splits([row, {**row, "clip_id":"y", "split":"test"}])
    with pytest.raises(ValueError):
        scoped(tmp_path, "../private")
    with pytest.raises(ValueError):
        preprocess(torch.zeros(1,8,64,64,3))
    assert preprocess(torch.full((1,8,64,64,3),255,dtype=torch.uint8)).min() == 1


def test_acquisition_excludes_pool_labels_and_counts_errors():
    picks, result = retrieve_failures([{"label":"walking", "clip_id":"failure"}], np.array([[1.,0.]]),
                                      np.array([[.8,.1,.1]]), np.array([[1.,0.],[0.,1.]]),
                                      np.array([[.5,.0,.5],[.01,.98,.01]]),1)
    assert picks.tolist() == [0] and result["true_class"] == "walking"
    items = [{"label":"walking"}]
    assert compare_distributions(items, items)["prediction_js_divergence_bits"] == 0
    assert compare_distributions(items, [{"label":"handwaving"}])["prediction_js_divergence_bits"] == 1


def test_stream_bounded_and_exact_presentation_timestamps(tmp_path):
    import time
    class Slow:
        record = {"version":"test"}
        backend, precision = "fixture", "fp32"
        @staticmethod
        def predict(x):
            assert x.shape == (8,64,64,3)
            time.sleep(.02)
            return {"model_version":"test"}
    video = tmp_path / "stream.mp4"
    with av.open(str(video), "w") as out:
        enc = out.add_stream("mpeg4", rate=25)
        enc.width, enc.height, enc.pix_fmt = 64,64,"yuv420p"
        for i in range(60):
            frame = av.VideoFrame.from_ndarray(np.full((64,64,3), i, np.uint8),format="rgb24")
            for packet in enc.encode(frame):
                out.mux(packet)
        for packet in enc.encode():
            out.mux(packet)
    log = tmp_path / "events.jsonl"
    s = replay(Slow(), video, log, window=8, capacity=1, paced=False)
    assert s["decoded_frames"] == 60 and s["max_queue"] <= 1 and s["dropped_windows"] > 0
    assert s["submitted_windows"] == s["processed_windows"] + s["dropped_windows"]
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["end_s"] == pytest.approx(59/25)
    assert last["start_s"] == pytest.approx(52/25)
    with pytest.raises(FileExistsError):
        replay(Slow(), video, log, window=8)
