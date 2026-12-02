import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

av = pytest.importorskip("av")
from p3.artifacts import file_digest
from p3.stream import replay


class SDK:
    record = {"version": "fixture"}
    backend = "fixture"
    precision = "fp32"

    def predict(self, frames):
        return {"model_version": "fixture"}


@pytest.fixture
def video(tmp_path):
    video = tmp_path / "example.mkv"
    with av.open(str(video), "w") as out:
        stream = out.add_stream("ffv1", rate=25)
        stream.width = stream.height = 64
        for i in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return video


def test_interrupted_inference_does_not_publish_partial_log(tmp_path, video):

    class FailingSDK(SDK):
        predictions = 0

        def predict(self, frames):
            self.predictions += 1
            if self.predictions > 1:
                raise RuntimeError("fixture model failed")
            return super().predict(frames)

    log = tmp_path / "stream.jsonl"
    with pytest.raises(RuntimeError, match="fixture model failed"):
        replay(FailingSDK(), video, log, window=8, capacity=12, paced=False)
    assert not log.exists() and not log.with_suffix(".summary.json").exists()
    summary = replay(SDK(), video, log, window=8, capacity=12, paced=False)
    assert summary["processed_windows"] == 5
    assert 1 <= summary["max_queue"] <= 5
    assert summary["source_sha256"] == file_digest(video)
    assert len(log.read_text().splitlines()) == 5
    with pytest.raises(ValueError, match="configuration"):
        replay(SDK(), video, tmp_path / "invalid.jsonl", deadline_ms=float("nan"))
    with pytest.raises(ValueError, match="configuration"):
        replay(SDK(), video, tmp_path / "invalid.jsonl", capacity=1.5)
    other = log.with_suffix(".log")
    replay(SDK(), video, other, window=8, capacity=12, paced=False)
    assert other.with_name("stream.log.stream-summary.json").is_file()


def test_stream_retries_interrupted_summary_publication(tmp_path, video, monkeypatch):
    import p3.stream as streaming

    log = tmp_path / "recover.jsonl"
    summary = log.with_suffix(".summary.json")
    original = streaming.write_json
    def interrupt(path, content):
        if path == summary:
            raise OSError("interrupted publication")
        original(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(streaming, "write_json", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            replay(SDK(), video, log, window=8, paced=False)
    assert log.exists() and not summary.exists()
    sha = file_digest(log)
    def unexpected_prediction(*_):
        pytest.fail("retry recomputed a completed prediction")
    monkeypatch.setattr(SDK, "predict", unexpected_prediction)
    recovered = replay(SDK(), video, log, window=8, paced=False)
    assert recovered == json.loads(summary.read_text()) and sha == file_digest(log)
    assert not list((tmp_path / ".p3-streams").glob("*.json"))


def test_concurrent_stream_writers_publish_once(tmp_path, video):
    log = tmp_path / "concurrent.jsonl"
    def submit(_):
        try:
            return replay(SDK(), video, log, window=8, capacity=12, paced=False)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, range(2)))
    assert results.count(None) == 1
    assert len(log.read_text().splitlines()) == 5
    assert json.loads(log.with_suffix(".summary.json").read_text()) in results


def test_robot_encoding_concurrency_and_timestamp_failure(tmp_path):
    from PIL import Image
    from p3.robot_replay import encode

    work = tmp_path / "work"
    work.mkdir()
    Image.new("RGB", (16, 16), "red").save(work / "frame.png")
    manifest = work / "tum-sensors.jsonl"
    def write(times):
        manifest.write_text("".join(json.dumps({"relative_s": t, "rgb_path": "work/frame.png"}) + "\n"
                                    for t in times))

    write([0, .04, .08])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(encode, [tmp_path] * 2))
    receipt = json.loads((tmp_path / "reports/deployment/robot-replay.json").read_text())
    assert receipt in results and receipt["source_manifest_sha256"] == file_digest(manifest)
    assert receipt["video_sha256"] == file_digest(work / "robot-replay.mkv")
    for result in results:
        assert file_digest(tmp_path / result["video_path"]) == result["video_sha256"]
    write([0, .0002])
    with pytest.raises(ValueError, match="millisecond"):
        encode(tmp_path)
    assert receipt["video_sha256"] == file_digest(work / "robot-replay.mkv")
