"""Phase 1 验收：数据模型。

要点：
- 各 *Metrics 模型字段允许 None（gold 缺失场景）。
- CaptionOutput / Chapter / Event 能从打标 JSON 直接构造。
- FullEvalReport 默认即可序列化。
"""

from __future__ import annotations

import json

import pytest

from qc.models import (
    AggregateScore,
    CaptionOutput,
    CausalMetrics,
    Chapter,
    CrossChapterMetrics,
    EntityMetrics,
    EvalMode,
    Event,
    FactualMetrics,
    FullEvalReport,
    NarrativeMetrics,
    StructuralResult,
    TemporalMetrics,
    Violation,
)


def test_event_minimal_fields():
    ev = Event(event_id="e1", start_time="[00:00:00.000]", end_time="[00:00:05.000]")
    assert ev.event_id == "e1"
    assert ev.key_frame_times == []
    assert ev.characters_in_event == []


def test_caption_output_from_dict():
    payload = {
        "video_path": "/x/y.mp4",
        "video_summary": "demo",
        "chapters": [
            {
                "chapter_id": "c1",
                "title": "intro",
                "chapter_summary": "summary",
                "start_time": "[00:00:00.000]",
                "end_time": "[00:00:10.000]",
                "events": [
                    {
                        "event_id": "e1",
                        "start_time": "[00:00:00.000]",
                        "end_time": "[00:00:05.000]",
                        "step1_objective_visual": "s1",
                        "step2_contextual_reasoning": "s2",
                        "step3_synthesized_dense_caption": "s3",
                    }
                ],
            }
        ],
    }
    co = CaptionOutput.model_validate(payload)
    assert len(co.chapters) == 1
    assert co.chapters[0].events[0].step1_objective_visual == "s1"


def test_extra_fields_allowed():
    # extra="allow" 保证未知字段不会让模型构造失败
    ev = Event(
        event_id="e1",
        start_time="[00:00:00.000]",
        end_time="[00:00:01.000]",
        future_field="hello",  # type: ignore[call-arg]
    )
    dumped = ev.model_dump()
    assert dumped.get("future_field") == "hello"


def test_metrics_models_allow_none():
    # 所有 *Metrics 模型应能无参实例化，并保有 None 字段
    tm = TemporalMetrics()
    assert tm.event_iou_mean is None
    assert tm.soda_c is None
    assert tm.event_duration_stats == {}

    fm = FactualMetrics()
    for f in ("IR", "AR", "CR", "hallucination_rate", "omission_rate"):
        assert getattr(fm, f) is None

    cm = CausalMetrics()
    for f in ("physical_score", "motivational_score", "psychological_score", "groundedness"):
        assert getattr(cm, f) is None

    nm = NarrativeMetrics()
    for f in ("chapter_summary_consistency", "element_fidelity", "unit_coverage", "unit_coherence"):
        assert getattr(nm, f) is None

    cc = CrossChapterMetrics()
    for f in ("video_summary_coverage", "transition_quality", "theme_consistency"):
        assert getattr(cc, f) is None

    em = EntityMetrics()
    assert em.cross_event_consistency is None


def test_structural_result_with_violation():
    sr = StructuralResult(
        passed=False,
        violations=[
            Violation(
                level="event",
                type="bad_timestamp",
                location={"chapter_id": "c1", "event_id": "e1"},
                message="end_time before start_time",
            )
        ],
    )
    assert sr.passed is False
    assert sr.violations[0].location["event_id"] == "e1"


def test_full_eval_report_serializable():
    rep = FullEvalReport(
        mode=EvalMode(has_gold=False, label="Reference-Free"),
        structural=StructuralResult(passed=True),
    )
    s = rep.model_dump_json()
    obj = json.loads(s)
    assert obj["mode"]["has_gold"] is False
    assert obj["temporal"]["soda_c"] is None
    # 缺指标层默认存在但全 None
    assert obj["factual"]["IR"] is None


def test_aggregate_score_defaults():
    a = AggregateScore()
    assert a.total is None
    assert a.skipped_metrics == []
