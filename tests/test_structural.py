"""Phase 2 验收：结构校验。

验收标准：
- 用 sample_candidate.json 跑：返回 passed=True 或列出真实存在的问题。
- 故意破坏一个时间戳后 passed=False 且 violations 准确定位。
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from qc.models import CaptionOutput, CharacterAppearance, Chapter, Event, StructuralResult
from qc.nodes.structural import run_structural, summarize_violations
from qc.utils import load_caption_json

FIXTURE = Path(__file__).parent / "fixtures" / "sample.json"


# ---------------------------------------------------------------------------
# Normal case：真实样例必须 passed
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def caption() -> CaptionOutput:
    if not FIXTURE.exists():
        pytest.skip(f"fixture not present: {FIXTURE}")
    return load_caption_json(FIXTURE)


def test_real_sample_passes(caption: CaptionOutput):
    res = run_structural(caption)
    assert isinstance(res, StructuralResult)
    if not res.passed:
        # 真实样例之前手工检查过完全干净；若意外失败，把详情打出来便于排查
        details = "\n".join(
            f"  [{v.level}] {v.type} @ {v.location} :: {v.message}"
            for v in res.violations
        )
        pytest.fail(f"sample.json 结构校验未通过：\n{details}")


# ---------------------------------------------------------------------------
# 工具：构造最小合法 caption
# ---------------------------------------------------------------------------


def _minimal_caption() -> CaptionOutput:
    return CaptionOutput(
        video_path="/x.mp4",
        video_summary="demo",
        chapters=[
            Chapter(
                chapter_id="ch_01",
                title="t",
                chapter_summary="s",
                start_time="[00:00:00.000]",
                end_time="[00:00:10.000]",
                events=[
                    Event(
                        event_id="ev_01_001",
                        start_time="[00:00:00.000]",
                        end_time="[00:00:05.000]",
                        step1_objective_visual="s1",
                        step3_synthesized_dense_caption="s3",
                        key_frame_times=["[00:00:02.000]"],
                    ),
                    Event(
                        event_id="ev_01_002",
                        start_time="[00:00:05.000]",
                        end_time="[00:00:10.000]",
                        step1_objective_visual="s1",
                        step3_synthesized_dense_caption="s3",
                    ),
                ],
            )
        ],
    )


def test_minimal_caption_passes():
    res = run_structural(_minimal_caption())
    assert res.passed
    assert res.violations == []


# ---------------------------------------------------------------------------
# Degraded cases：每种违规至少一个测试，验证 type 与 location 准确
# ---------------------------------------------------------------------------


def test_first_chapter_not_starting_at_zero():
    co = _minimal_caption()
    co.chapters[0].start_time = "[00:00:01.000]"
    co.chapters[0].events[0].start_time = "[00:00:01.000]"
    res = run_structural(co)
    assert not res.passed
    types = {v.type for v in res.violations}
    assert "coverage_gap" in types


def test_bad_timestamp_on_event():
    co = _minimal_caption()
    co.chapters[0].events[0].end_time = "not-a-time"
    res = run_structural(co)
    assert not res.passed
    bad = [v for v in res.violations if v.type == "bad_timestamp"]
    assert bad, "应该捕获 bad_timestamp"
    assert any(v.location.get("event_id") == "ev_01_001" for v in bad), \
        "violation 必须能定位到具体 event_id"


def test_inverted_event_interval():
    co = _minimal_caption()
    # 让 end <= start
    co.chapters[0].events[1].start_time = "[00:00:09.000]"
    co.chapters[0].events[1].end_time = "[00:00:09.000]"
    res = run_structural(co)
    assert not res.passed
    assert any(v.type == "bad_timestamp" and "<= start_time" in v.message
               for v in res.violations)


def test_chapter_gap_between_adjacent_chapters():
    co = _minimal_caption()
    co.chapters.append(
        Chapter(
            chapter_id="ch_02",
            start_time="[00:00:11.000]",  # 与上章 end=10.000 之间留 1s 间隙
            end_time="[00:00:15.000]",
            events=[
                Event(
                    event_id="ev_02_001",
                    start_time="[00:00:11.000]",
                    end_time="[00:00:15.000]",
                    step1_objective_visual="s1",
                    step3_synthesized_dense_caption="s3",
                )
            ],
        )
    )
    res = run_structural(co)
    assert not res.passed
    gaps = [v for v in res.violations if v.type == "gap" and v.level == "chapter"]
    assert gaps, "应捕获 chapter 间 gap"
    assert any(v.location.get("chapter_id") == "ch_02" for v in gaps)


def test_event_overlap_within_chapter():
    co = _minimal_caption()
    # 让第二个 event 与第一个重叠
    co.chapters[0].events[1].start_time = "[00:00:04.000]"
    res = run_structural(co)
    assert not res.passed
    over = [v for v in res.violations if v.type == "overlap" and v.level == "event"]
    assert over
    v = over[0]
    assert v.location.get("event_id") == "ev_01_002"
    assert v.location.get("prev_event_id") == "ev_01_001"


def test_event_boundary_misaligned_with_chapter():
    co = _minimal_caption()
    co.chapters[0].events[-1].end_time = "[00:00:09.000]"  # 不到 chapter end 10.000
    res = run_structural(co)
    assert not res.passed
    mis = [v for v in res.violations if v.type == "boundary_misalign"]
    assert mis
    assert any(v.location.get("event_id") == "ev_01_002" for v in mis)


def test_missing_step1_field():
    co = _minimal_caption()
    co.chapters[0].events[0].step1_objective_visual = ""
    res = run_structural(co)
    assert not res.passed
    miss = [v for v in res.violations
            if v.type == "missing_field" and "step1" in v.message]
    assert miss
    assert miss[0].location.get("event_id") == "ev_01_001"


def test_missing_step3_field():
    co = _minimal_caption()
    co.chapters[0].events[1].step3_synthesized_dense_caption = "   "  # 全空白
    res = run_structural(co)
    assert not res.passed
    miss = [v for v in res.violations
            if v.type == "missing_field" and "step3" in v.message]
    assert miss
    assert miss[0].location.get("event_id") == "ev_01_002"


def test_keyframe_out_of_event_range():
    co = _minimal_caption()
    co.chapters[0].events[0].key_frame_times = ["[00:00:08.000]"]  # 超出 [0,5] 范围
    res = run_structural(co)
    assert not res.passed
    kf = [v for v in res.violations if v.type == "keyframe_out_of_range"]
    assert kf
    assert kf[0].location.get("event_id") == "ev_01_001"
    assert kf[0].location.get("key_frame_time") == "[00:00:08.000]"


def test_character_not_in_step3():
    co = _minimal_caption()
    co.chapters[0].events[0].characters_in_event = [
        CharacterAppearance(name="[幽灵]", desc="一个 step3 里没有的角色")
    ]
    res = run_structural(co)
    assert not res.passed
    char = [v for v in res.violations if v.type == "character_not_in_step3"]
    assert char
    assert char[0].location.get("character") == "[幽灵]"


def test_empty_video_summary_top_level():
    co = _minimal_caption()
    co.video_summary = ""
    res = run_structural(co)
    assert not res.passed
    top = [v for v in res.violations if v.level == "video" and v.type == "missing_field"]
    assert top
    assert "video_summary" in top[0].message


def test_summarize_violations():
    co = _minimal_caption()
    co.chapters[0].events[0].step1_objective_visual = ""
    co.chapters[0].events[1].step3_synthesized_dense_caption = ""
    res = run_structural(co)
    counts = summarize_violations(res.violations)
    assert counts.get("missing_field", 0) >= 2


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_chapter_events_list():
    co = _minimal_caption()
    co.chapters[0].events = []
    res = run_structural(co)
    assert not res.passed
    miss = [v for v in res.violations
            if v.type == "missing_field" and "events" in v.message]
    assert miss


def test_no_chapters():
    co = CaptionOutput(video_path="/x.mp4", video_summary="demo", chapters=[])
    res = run_structural(co)
    assert not res.passed
    types = {v.type for v in res.violations}
    assert "missing_field" in types
