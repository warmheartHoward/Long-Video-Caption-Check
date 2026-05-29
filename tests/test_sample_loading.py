"""验证真实样例 sample.json 能被正确加载。

样例文件目前混入了 NBSP（U+00A0）作为缩进，标准 json.loads 会失败。
load_caption_json() 必须在解析前归一化这些非法空白字符。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qc.models import CaptionOutput, CharacterAppearance
from qc.utils import load_caption_json, load_caption_raw, parse_timestamp

FIXTURE = Path(__file__).parent / "fixtures" / "sample.json"


@pytest.fixture(scope="module")
def caption() -> CaptionOutput:
    if not FIXTURE.exists():
        pytest.skip(f"fixture not present: {FIXTURE}")
    return load_caption_json(FIXTURE)


def test_load_caption_json_parses(caption: CaptionOutput):
    assert isinstance(caption, CaptionOutput)
    assert caption.video_path
    assert caption.video_summary
    assert len(caption.chapters) >= 1


def test_chapters_have_continuous_timestamps(caption: CaptionOutput):
    """章节首尾应相连——这是结构校验的硬约束之一，先在加载层验证 schema 没问题。"""
    for i in range(len(caption.chapters) - 1):
        end = parse_timestamp(caption.chapters[i].end_time)
        start_next = parse_timestamp(caption.chapters[i + 1].start_time)
        assert abs(end - start_next) <= 1e-3, (
            f"chapter {i} end ({end}) != chapter {i+1} start ({start_next})"
        )


def test_first_chapter_starts_at_zero(caption: CaptionOutput):
    assert parse_timestamp(caption.chapters[0].start_time) == 0.0


def test_events_present_with_required_step_fields(caption: CaptionOutput):
    total_events = 0
    for ch in caption.chapters:
        for ev in ch.events:
            total_events += 1
            assert ev.event_id
            assert ev.start_time and ev.end_time
            assert ev.step1_objective_visual, f"empty step1 in {ev.event_id}"
            assert ev.step3_synthesized_dense_caption, f"empty step3 in {ev.event_id}"
    assert total_events > 0


def test_characters_in_event_uses_object_schema(caption: CaptionOutput):
    """实际样例中 characters_in_event 是对象列表，验证模型正确解析为 CharacterAppearance。"""
    found_any = False
    for ch in caption.chapters:
        for ev in ch.events:
            for c in ev.characters_in_event:
                assert isinstance(c, CharacterAppearance)
                assert c.name  # 至少有 name
                found_any = True
    assert found_any, "样例中应至少有一个非空 characters_in_event"


def test_extra_top_level_field_preserved():
    """sample.json 含 stage3_confidence 字段，未在 schema 声明，应通过 extra=allow 保留。"""
    raw = load_caption_raw(FIXTURE)
    # raw dict 中应包含此字段
    if "stage3_confidence" in raw:
        co = load_caption_json(FIXTURE)
        dumped = co.model_dump()
        assert "stage3_confidence" in dumped, "extra='allow' 应保留 stage3_confidence"


def test_nbsp_normalization_smoke(tmp_path):
    """构造一份包含 NBSP 的最小 JSON，验证 load_caption_raw 能解析。"""
    bad = (
        "{\n"
        "  \"video_path\": \"/x.mp4\",\n"
        "  \"video_summary\": \"hi\",\n"
        "  \"chapters\": []\n"
        "}\n"
    )
    p = tmp_path / "bad.json"
    p.write_text(bad, encoding="utf-8")
    d = load_caption_raw(p)
    assert d["video_path"] == "/x.mp4"
