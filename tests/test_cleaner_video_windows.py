"""v2.x 缺少视频时间戳时，清洗窗口必须按 episode 真实长度补齐。"""

from __future__ import annotations

from pathlib import Path

from pipeline.cleaner.manual import _collect_video_windows

CAM = "observation.images.cam_front"


class _StubDataset:
    fps = 30.0
    video_features = [CAM]

    def __init__(self, length: int, from_ts: float, to_ts: float, video: Path):
        self._length = length
        self._from = from_ts
        self._to = to_ts
        self._video = video

    def meta_row(self, ep):  # noqa: ARG002
        return {"length": self._length}

    def video_location(self, cam, ep):  # noqa: ARG002
        return self._video, self._from, self._to


def _windows(ds, trim_plan=None):
    return _collect_video_windows(
        ds, [{"new": 0, "old": 0, "seg": None}],
        trim_plan or {}, {}, {}, [],
    )


def test_missing_timestamps_filled_from_length(tmp_path):
    video = tmp_path / "episode_000000.mp4"
    video.write_bytes(b"fake")
    ds = _StubDataset(length=131, from_ts=0.0, to_ts=-1.0, video=video)

    win = _windows(ds)[0][CAM]
    assert win["from"] == 0.0
    assert abs(win["to"] - 131 / 30.0) < 1e-9


def test_missing_timestamps_with_trim(tmp_path):
    video = tmp_path / "episode_000000.mp4"
    video.write_bytes(b"fake")
    ds = _StubDataset(length=131, from_ts=0.0, to_ts=-1.0, video=video)

    win = _windows(ds, {0: {"head_frames": 10, "tail_frames": 5}})[0][CAM]
    assert abs(win["from"] - 10 / 30.0) < 1e-9
    assert abs(win["to"] - (131 - 5) / 30.0) < 1e-9


def test_valid_timestamps_untouched(tmp_path):
    video = tmp_path / "episode_000000.mp4"
    video.write_bytes(b"fake")
    ds = _StubDataset(length=131, from_ts=2.0, to_ts=6.0, video=video)

    win = _windows(ds)[0][CAM]
    assert win["from"] == 2.0
    assert win["to"] == 6.0
