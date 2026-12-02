import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import av
import numpy as np
import pytest

from p3.corpus import build, decode, publish, sample_indices
from p3.data_sources import CONFIG, atomic_bytes, digest, extract_videos, fetch
from p3.data_tum import nearest, register, timed_entries


def recording(root: Path, name: str):
    source = root / (name + ".mkv")
    with av.open(str(source), "w") as out:
        stream = out.add_stream("ffv1", rate=25)
        stream.width, stream.height = 18, 14
        stream.pix_fmt = "yuv444p"
        for i, pts in enumerate([0, 1, 2, 4, 7, 8, 9, 10, 12, 14]):
            frame = av.VideoFrame.from_ndarray(
                np.full((14, 18, 3), i * 9, np.uint8), format="rgb24"
            )
            frame.pts = pts
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return dict(
        recording_id=name,
        source_path=source.name,
        subject="person11",
        split="train",
        label="walking",
        scene="outdoor",
        scenario=1,
        ranges=[(2, 9), (4, 15)],
    )


def test_vfr_cache_repair_and_exclusion(tmp_path):
    item = recording(tmp_path, "video")
    first = decode(tmp_path, item, reuse=True)
    assert first["cache_hit"] is False
    (row,) = first["rows"]
    assert row["frame_range"] == [2, 9] and row["sample_indices"] == list(range(1, 9))
    assert row["sample_times_s"] == pytest.approx(
        [0.04, 0.08, 0.16, 0.28, 0.32, 0.36, 0.40, 0.48]
    )
    assert (row["start_s"], row["end_s"]) == pytest.approx((0.04, 0.56))
    assert first["exclusions"][0]["range"] == [4, 15]
    frames = tmp_path / row["frames_path"]
    assert np.load(frames, allow_pickle=False).shape == (8, 64, 64, 3)
    assert decode(tmp_path, item, True)["cache_hit"]
    frames.write_bytes(b"torn previous artifact")
    repaired = decode(tmp_path, item, True)
    assert repaired["rows"] == first["rows"] and not repaired["cache_hit"]
    record = frames.with_name("complete.json")
    bad = json.loads(record.read_text())
    bad["rows"][0]["start_s"] = -1000
    record.write_text(json.dumps(bad))
    assert decode(tmp_path, item, True)["rows"] == first["rows"]
    assert decode(tmp_path, {**item, "ranges": [(1, 8)]}, True)["key"] != first["key"]


def test_daft_matches_serial_and_failure_preserves_publication(tmp_path):
    pytest.importorskip("daft")
    items = [recording(tmp_path, s) for s in ("one", "two")]
    serial, _ = build(tmp_path, items, 1, "serial", False)
    parallel, stats = build(tmp_path, items, 2, "daft", False)
    assert serial == parallel
    publish(tmp_path, parallel, stats)
    manifest = tmp_path / "work/clips.jsonl"
    previous = manifest.read_bytes()
    atomic_bytes(tmp_path / items[-1]["source_path"], b"bad container")
    with pytest.raises(Exception):
        build(tmp_path, items, 2, "daft", True)
    assert manifest.read_bytes() == previous


def test_decoder_reads_same_source_snapshot_it_hashed(tmp_path, monkeypatch):
    item = recording(tmp_path, "source")
    source = tmp_path / item["source_path"]
    source_hash = digest(source)
    replacement = tmp_path / "new-source"
    replacement.write_bytes(b"new source published during decoding")
    av_open = av.open

    def swap_then_open(*args, **kwargs):
        try:
            replacement.replace(source)
        except PermissionError:
            pytest.skip("filesystem prevents replacing an open recording")
        return av_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", swap_then_open)
    result = decode(tmp_path, item, False)
    assert result["source_sha256"] == source_hash and result["rows"]
    assert source.read_bytes() == b"new source published during decoding"


def test_split_and_sampling_contract():
    split = json.loads(CONFIG.read_text())["split_subjects"]
    subjects = sum(split.values(), [])
    assert sorted(subjects) == list(range(1, 26))
    assert sample_indices(1, 2) == [0] * 4 + [1] * 4
    with pytest.raises(ValueError):
        sample_indices(0, 2)


def test_timestamp_alignment(tmp_path):
    table = tmp_path / "rgb.txt"
    table.write_text("# indexed RGB\n2.0 rgb/2.png\n1.999 rgb/1.png\n")
    rows, disorder, ambiguous = timed_entries(table, 1)
    assert ambiguous == []
    assert disorder == 1 and rows[0][0] == 1999000000
    assert nearest([], 300, 100) is None
    assert nearest([1, 5], 3, 2) == 0
    assert nearest([1, 5], 10, 4) is None
    table.write_text("1.0 a\n1.00 b\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        timed_entries(table, 1)
    rows, _, ambiguous = timed_entries(table, 1, exclude_ambiguous=True)
    assert rows == [] and ambiguous == [
        {"timestamp_ns": 1000000000, "excluded_rows": 2}
    ]


def test_acquisition_verifies_before_publication(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.write_bytes(b"verified bytes")
    cache = tmp_path / "work/cache"
    fetch(cache, upstream.as_uri(), digest(upstream))
    assert digest(cache) == digest(upstream)
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(cache, upstream.as_uri(), "0" * 64)
    assert cache.read_bytes() == b"verified bytes"


def test_sensor_registration_preserves_rgb_without_optional_streams(tmp_path):
    from PIL import Image

    base = tmp_path / "source"
    (base / "rgb").mkdir(parents=True)
    Image.new("RGB", (3, 2)).save(base / "rgb/one.png")
    (base / "rgb.txt").write_text("1.0 rgb/one.png\n")
    (base / "groundtruth.txt").write_text("1.0 0 0 0 0 0 0 1\n" * 2)
    report = register(tmp_path, base, "source-hash", tolerance_ms=20)
    assert report["sensor_rows"] == 1 and report["source_mocap"] == 2
    assert report["matched_depth"] == report["matched_mocap"] == 0
    row = json.loads((tmp_path / "work/tum-sensors.jsonl").read_text())
    assert (tmp_path / row["rgb_path"]).is_file()
    assert row["depth_path"] is None and row["pose_xyz_qxyzw"] is None


def test_archive_member_cannot_choose_extraction_path(tmp_path):
    archive = tmp_path / "walking.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../../person11_walking_d1_uncomp.avi", b"frame bytes")
        z.writestr("../../escape", b"unrelated")
    extract_videos(tmp_path, archive)
    assert (
        tmp_path / "work/raw/walking/person11_walking_d1_uncomp.avi"
    ).read_bytes() == b"frame bytes"
    assert not (tmp_path / "escape").exists()


def test_benchmark_output_is_isolated_from_live_inputs(tmp_path):
    item = recording(tmp_path, "source")
    live = decode(tmp_path, item, reuse=False)
    scratch = tmp_path / "work/corpus-benchmark"
    benchmark = decode(tmp_path, item, reuse=False, artifact_root=scratch)
    assert benchmark["rows"] == live["rows"]
    path = Path(live["rows"][0]["frames_path"])
    assert (scratch / path).is_file()
    (scratch / path).write_bytes(b"scratch failure")
    assert decode(tmp_path, item, reuse=True)["cache_hit"]


def test_worker_termination_between_outputs_resumes(tmp_path):
    item = recording(tmp_path, "interrupted")
    item["ranges"] = [(1, 8), (2, 9)]
    previous = tmp_path / "work/clips.jsonl"
    atomic_bytes(previous, b'{"clip_id":"previous-publication"}\n')
    plan = tmp_path / "job.json"
    plan.write_text(json.dumps(item))
    # Exit at the durability boundary after the first tensor. The OS terminates
    # this worker before it can produce the second tensor or the completion record.
    worker = """
import json, os, sys
from pathlib import Path
import p3.corpus as corpus
root = Path(sys.argv[1])
write = corpus.atomic_bytes
def fail_after_first_tensor(path, content):
    write(path, content)
    if path.suffix == '.npy':
        os._exit(86)
corpus.atomic_bytes = fail_after_first_tensor
corpus.decode(root, json.loads((root/'job.json').read_text()), True)
"""
    result = subprocess.run([sys.executable, "-c", worker, str(tmp_path)], timeout=30)
    assert result.returncode == 86
    assert previous.read_bytes() == b'{"clip_id":"previous-publication"}\n'
    assert len(list((tmp_path / "work/frames").rglob("*.npy"))) == 1
    assert not list((tmp_path / "work/frames").rglob("complete.json"))
    resumed = decode(tmp_path, item, True)
    assert not resumed["cache_hit"] and len(resumed["rows"]) == 2
    assert decode(tmp_path, item, True)["cache_hit"]
    publish(tmp_path, resumed["rows"], {"mode": "recovery-test"})
    assert len(previous.read_text().splitlines()) == 2
