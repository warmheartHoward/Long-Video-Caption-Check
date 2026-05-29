"""Phase 1 验收：工具函数。"""

from __future__ import annotations

import pytest

from qc.utils import (
    approx_equal,
    format_timestamp,
    interval_overlap,
    iou_interval,
    parse_timestamp,
    safe_div,
    slice_frames_by_time,
    stat_summary,
)


# ---- parse_timestamp ----

def test_parse_timestamp_canonical():
    assert parse_timestamp("[00:01:33.500]") == pytest.approx(93.5)


def test_parse_timestamp_without_brackets():
    assert parse_timestamp("00:00:10.250") == pytest.approx(10.25)


def test_parse_timestamp_zero():
    assert parse_timestamp("[00:00:00.000]") == 0.0


def test_parse_timestamp_invalid():
    with pytest.raises(ValueError):
        parse_timestamp("not-a-time")
    with pytest.raises(ValueError):
        parse_timestamp("[00:99:00.000]")  # minutes out of range


def test_format_timestamp_roundtrip():
    for s in ["[00:00:00.000]", "[00:01:33.500]", "[01:23:45.678]"]:
        assert format_timestamp(parse_timestamp(s)) == s


def test_format_timestamp_negative():
    with pytest.raises(ValueError):
        format_timestamp(-1.0)


# ---- iou & overlap ----

def test_iou_identical_intervals():
    assert iou_interval((0.0, 10.0), (0.0, 10.0)) == 1.0


def test_iou_disjoint_intervals():
    assert iou_interval((0.0, 1.0), (2.0, 3.0)) == 0.0


def test_iou_half_overlap():
    # [0, 2] vs [1, 3]: inter = 1, union = 3
    assert iou_interval((0.0, 2.0), (1.0, 3.0)) == pytest.approx(1.0 / 3.0)


def test_iou_contained():
    # [0, 10] vs [2, 4]: inter = 2, union = 10
    assert iou_interval((0.0, 10.0), (2.0, 4.0)) == pytest.approx(0.2)


def test_iou_reversed_raises():
    with pytest.raises(ValueError):
        iou_interval((5.0, 1.0), (0.0, 2.0))


def test_interval_overlap_no_overlap():
    assert interval_overlap((0.0, 1.0), (2.0, 3.0)) == 0.0


def test_interval_overlap_partial():
    assert interval_overlap((0.0, 5.0), (3.0, 8.0)) == pytest.approx(2.0)


# ---- helpers ----

def test_approx_equal():
    assert approx_equal(1.0, 1.0005)
    assert not approx_equal(1.0, 1.5)


def test_safe_div():
    assert safe_div(10, 2) == 5
    assert safe_div(10, 0) == 0.0
    assert safe_div(10, 0, default=-1.0) == -1.0


def test_stat_summary_empty():
    s = stat_summary([])
    assert s["mean"] == 0 and s["count"] == 0


def test_stat_summary_basic():
    s = stat_summary([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == pytest.approx(2.5)
    assert s["median"] == pytest.approx(2.5)
    assert s["min"] == 1.0
    assert s["max"] == 4.0
    assert s["count"] == 4


# ---- frame slicing ----

def test_slice_frames_by_time_missing_dir(tmp_path):
    # 目录不存在 → 空列表
    assert slice_frames_by_time(tmp_path / "missing", 0.0, 1.0) == []


def test_slice_frames_by_seconds_naming(tmp_path):
    # 命名约定 2：frame_<seconds>.jpg
    for sec in (0.0, 0.5, 1.0, 2.0, 3.5):
        (tmp_path / f"frame_{sec}.jpg").write_bytes(b"x")
    out = slice_frames_by_time(tmp_path, 0.5, 2.0)
    names = [p.name for p in out]
    assert "frame_0.5.jpg" in names
    assert "frame_1.0.jpg" in names
    assert "frame_2.0.jpg" in names
    assert "frame_0.0.jpg" not in names
    assert "frame_3.5.jpg" not in names
