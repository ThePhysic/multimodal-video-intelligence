import hashlib
import json

import numpy as np
import pytest

from p3.artifacts import digest, file_digest, write_json
from p3.vision import SearchIndex, rank


def test_estimated_filters_do_not_use_publisher_labels():
    rows = [
        dict(
            clip_id="a",
            split="test",
            label="walking",
            predicted_action="handwaving",
            predicted_scene="indoor",
        ),
        dict(
            clip_id="b",
            split="test",
            label="handwaving",
            predicted_action="walking",
            predicted_scene="outdoor",
        ),
    ]
    vectors = np.eye(2)
    assert [r["clip_id"] for r in rank(rows, vectors, action="walking")] == ["b"]
    assert [r["clip_id"] for r in rank(rows, vectors, np.array([0.2, 0.8]))] == [
        "b",
        "a",
    ]
    assert not rank(rows, vectors, scene="indoor", action="walking")
    assert not rank(rows, vectors, split="train")
    assert (
        rank(rows, vectors, np.ones(2), offset=1, limit=1)[0]["clip_id"]
        == sorted(["a", "b"], key=lambda x: hashlib.sha256(x.encode()).digest())[1]
    )
    with pytest.raises(ValueError):
        rank(rows, vectors, offset=-1)


def test_interval_overlap_recording_and_uncertainty_filters():
    rows = [
        dict(
            clip_id=name,
            recording_id=rec,
            start_s=start,
            end_s=end,
            action_confidence=conf,
        )
        for name, rec, start, end, conf in [
            ("a", "r", 0, 2, 0.4),
            ("b", "r", 2, 4, 0.7),
            ("c", "s", 1, 3, 0.3),
        ]
    ]
    vectors = np.eye(3)

    def select(**kw):
        return {r["clip_id"] for r in rank(rows, vectors, **kw)}

    assert select(recording_id="r", start_s=2) == {"b"}
    assert select(recording_id="r", end_s=2, max_confidence=0.4) == {"a"}
    assert select(start_s=1.25, end_s=2.75, max_confidence=0.4) == {"a", "c"}
    assert select(max_confidence=0) == set()
    for invalid in (
        {"start_s": -1},
        {"end_s": float("inf")},
        {"start_s": 3, "end_s": 3},
        {"max_confidence": 1.01},
        {"max_confidence": float("nan")},
        {"recording_id": " "},
    ):
        with pytest.raises(ValueError):
            select(**invalid)


def test_generation_checksums_and_cached_text_query(tmp_path):
    staging = tmp_path / "new"
    staging.mkdir()
    (staging / "rows.jsonl").write_text(
        json.dumps(
            dict(
                clip_id="c",
                split="test",
                predicted_action="walking",
                predicted_scene="outdoor",
            )
        )
    )
    np.save(staging / "vectors.npy", np.array([[0.0, 1.0]]))
    np.save(staging / "queries.npy", np.array([[0.0, 1.0]]))
    meta = dict(
        rows_sha256=file_digest(staging / "rows.jsonl"),
        queries_sha256=file_digest(staging / "queries.npy"),
        vectors_sha256=file_digest(staging / "vectors.npy"),
        query_text=["a person walking"],
        taxonomy={"action": ["walking"], "scene": ["outdoor"]},
    )
    gen = digest(meta)
    write_json(staging / "index.json", meta)
    staging.rename(tmp_path / gen)
    (tmp_path / "CURRENT").write_text(gen)
    index = SearchIndex(tmp_path)
    assert (
        index.search("a person walking", scene="outdoor")[0]["annotation_version"]
        == gen
    )
    with pytest.raises(ValueError, match="unknown action"):
        index.search(action="invalid")
    (tmp_path / gen / "rows.jsonl").write_text("corruption")
    with pytest.raises(ValueError, match="digest mismatch"):
        SearchIndex(tmp_path)


def test_actor_leak_and_published_relevance(tmp_path):
    pytest.importorskip("transformers")
    from p3.vision_study import load_rows, retrieval

    rows = [
        dict(
            clip_id=f"c{i}",
            split=split,
            subject="one",
            recording_id=str(i),
            predicted_action="walking",
            predicted_scene="outdoor",
        )
        for i, split in enumerate(["train", "dev", "test"])
    ]
    path = tmp_path / "clips.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="subject crosses"):
        load_rows(path, tmp_path)
    q = [{"text": "a person clapping", "action": "handclapping"}]
    result = retrieval(
        rows, np.ones((3, 2)), np.ones((1, 2)), q, {"c2": {"action": "handclapping"}}
    )
    assert result[0]["relevant_test_clips"] == 1
    assert result[0]["measurements"]["structured"]["ap"] == 0


def test_temporal_adapter_and_distillation_gradient():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from p3.vision_models import train_adapter

    torch.manual_seed(12)
    frames = torch.rand(6, 8, 12)
    prompts = [torch.randn(3, 12), torch.randn(2, 12)]
    cfg = dict(
        seed=13,
        adapter_rank=4,
        learning_rate=0.01,
        teacher_steps=3,
        student_steps=3,
        temperature=2,
    )
    truth = [torch.tensor([0, 1, 2, 0, 1, 2]), torch.tensor([0, 1, 0, 1, 0, 1])]
    teacher = train_adapter(frames, prompts, truth, cfg, scale=2)
    with torch.no_grad():
        soft = [(teacher(frames) @ p.T).softmax(-1) for p in prompts]
    student = train_adapter(frames, prompts, None, cfg, scale=2, soft_targets=soft)
    assert not torch.equal(student.up.weight, torch.zeros_like(student.up.weight))
    assert not torch.equal(teacher(frames.flip(1)), teacher(frames))


def test_feature_cache_reuses_valid_and_repairs_corrupt_rows(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace
    from p3.vision_study import features

    class CountingEncoder:
        model = SimpleNamespace(config=SimpleNamespace(projection_dim=2))
        bundle_digest = "test-model"
        device = torch.device("cpu")
        clips = 0

        def frames(self, batch):
            self.clips += len(batch)
            value = torch.zeros(len(batch), 8, 2)
            value[:, :, 0] = 1
            return value

    clip = tmp_path / "clip.npy"
    np.save(clip, np.zeros((8, 64, 64, 3), np.uint8))
    rows = [{"frames_path": str(clip)}]
    encoder = CountingEncoder()
    args = (
        encoder,
        {"teacher": {"revision": "test"}},
        "teacher",
        tmp_path,
        rows,
        [file_digest(clip)],
        1,
    )
    np.testing.assert_equal(features(*args).numpy(), features(*args).numpy())
    assert encoder.clips == 1
    (cached,) = (tmp_path / "features").rglob("*.npz")
    with np.load(cached) as archive:
        wrong = dict(archive)
    np.savez(cached, **{**wrong, "features": -wrong["features"]})
    assert features(*args)[0, 0, 0] == 1
    np.savez(cached, **{**wrong, "input": "another-clip"})
    assert features(*args)[0, 0, 0] == 1
    cached.write_bytes(b"truncated")
    assert torch.isfinite(features(*args)).all()
    assert encoder.clips == 4
    cached.unlink()
    np.save(clip, np.ones((8, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="frame digest differs"):
        features(*args)


def test_study_resolves_frame_paths_and_checks_split_content(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from p3.vision_study import load_rows

    path = tmp_path / "frames.npy"
    np.save(path, np.zeros((8, 64, 64, 3), np.uint8))
    rows = [
        {
            "clip_id": s,
            "recording_id": s,
            "subject": s,
            "split": s,
            "frames_path": "frames.npy",
        }
        for s in ("train", "dev", "test")
    ]
    manifest = tmp_path / "clips.jsonl"
    manifest.write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.chdir(tmp_path.parent)
    with pytest.raises(ValueError, match="frames_sha256 crosses"):
        load_rows(manifest, tmp_path)
    rows[0]["frames_sha256"] = "different"
    manifest.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="frame digest differs"):
        load_rows(manifest, tmp_path)


def test_released_encoder_rejects_modified_local_bundle(tmp_path):
    pytest.importorskip("transformers")
    from p3.vision_models import bundle_digest

    spec = {
        "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "weight": "pytorch_model.bin",
    }
    for name in (
        "config.json",
        "tokenizer.json",
        "preprocessor_config.json",
        spec["weight"],
    ):
        (tmp_path / name).write_bytes(b"wrong revision")
    with pytest.raises(ValueError, match="differ from the pinned model"):
        bundle_digest(tmp_path, spec)


def test_generation_retry_repairs_incomplete_existing_directory(tmp_path):
    from p3.vision_release import publish_generation

    dest = tmp_path / "recorded"
    dest.mkdir()
    (dest / "vectors.npy").write_bytes(b"truncated")
    for attempt in range(2):
        staging = tmp_path / str(attempt)
        staging.mkdir()
        (staging / "vectors.npy").write_bytes(b"complete")
        (staging / "index.json").write_bytes(b"metadata")
        publish_generation(staging, dest)
        assert (dest / "vectors.npy").read_bytes() == b"complete"
        assert (dest / "index.json").read_bytes() == b"metadata"


def test_shipped_index_install_search_and_preserve_existing_generation(tmp_path):
    import shutil
    from pathlib import Path
    from p3.vision_release import install

    release = tmp_path / "release/vision"
    shutil.copytree(Path(__file__).resolve().parents[1] / "release/vision", release)
    result = install(tmp_path)
    assert result["active_generation"] == result["installed_generation"]
    index = tmp_path / "work/vision/index"
    hits = SearchIndex(index).search("someone walking", split="test", limit=1)
    assert hits and hits[0]["predicted_action"] == "walking"
    other = "a" * 64
    (index / other).mkdir()
    (index / other / "marker").write_text("preserve")
    (index / "CURRENT").write_text(other)
    assert install(tmp_path)["active_generation"] == other
    assert (index / other / "marker").read_text() == "preserve"
    assert (
        install(tmp_path, activate=True)["active_generation"]
        == result["installed_generation"]
    )
    (release / result["installed_generation"] / "teacher-adapter.pt").write_bytes(
        b"invalid"
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        install(tmp_path)
    assert SearchIndex(index).search("someone walking", limit=1)
