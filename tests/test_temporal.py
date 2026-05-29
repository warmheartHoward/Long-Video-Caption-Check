"""Phase 3 验收：时序自洽指标 + 时间定位对齐函数。

验收：
- 用 sample.json 跑，Part A 全部得到合理值。
- Part B 在 gold=None 时全部返回 None，无报错。
- 纯数学函数：IoU / SODA_c / F1@thr 在 mock 数据上有正确结果。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qc.models import CaptionOutput
from qc.nodes.temporal import (
    compute_reference_free,
    iou_matrix,
    mean_iou_for_matched,
    precision_recall_f1_at_iou,
    run_temporal,
    soda_c,
)
from qc.utils import load_caption_json

FIXTURE = Path(__file__).parent / "fixtures" / "sample.json"


# ---------------------------------------------------------------------------
# Part A — reference-free 指标
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def caption() -> CaptionOutput:
    if not FIXTURE.exists():
        pytest.skip(f"fixture not present: {FIXTURE}")
    return load_caption_json(FIXTURE)


def test_part_a_on_real_sample(caption: CaptionOutput):
    """真实样例：5 章 / 80 events / 总时长 640.974s。

    断言基于已审计好的事实：
    - n events == 80
    - coverage_ratio ≈ 1.0（章节首尾相连且 events 覆盖完整）
    - event 最短 0.77s，最长 37.19s → 既有微碎切分也有大跨度
    """
    m = compute_reference_free(caption, micro_thresh=3.0, long_thresh=60.0)

    s = m["event_duration_stats"]
    assert s["count"] == 80
    assert s["min"] == pytest.approx(0.77, abs=0.02)
    assert s["max"] == pytest.approx(37.19, abs=0.02)

    # coverage_ratio: events 时长总和 / chapter 时长总和，应非常接近 1
    assert m["coverage_ratio"] == pytest.approx(1.0, abs=1e-3)

    # 至少有一些微碎事件（< 3s），但不应过半
    assert 0.0 < m["micro_segmentation_ratio"] < 0.5

    # 没有 > 60s 的大跨度事件
    assert m["long_event_ratio"] == 0.0

    # chapter_event_count_stats: 5 章
    cec = m["chapter_event_count_stats"]
    assert cec["count"] == 5
    # 章节 event 数在 4..29 之间（来自我们对 sample 的审计）
    assert cec["min"] == 4
    assert cec["max"] == 29

    # keyframe_density: 144 KFTs / 640.974s
    assert m["keyframe_density"] == pytest.approx(144 / 640.974, abs=1e-3)


def test_run_temporal_no_gold_returns_none_for_part_b(caption: CaptionOutput):
    tm = run_temporal(caption, gold=None)
    # Part A 必算
    assert tm.event_duration_stats["count"] == 80
    assert tm.coverage_ratio == pytest.approx(1.0, abs=1e-3)
    # Part B 必为 None
    assert tm.chapter_iou_mean is None
    assert tm.chapter_f1 is None
    assert tm.event_iou_mean is None
    assert tm.soda_c is None
    assert tm.f1_at_05 is None
    assert tm.recall_at_thresholds is None
    assert tm.precision_at_thresholds is None
    assert tm.acc_gqa is None


# ---------------------------------------------------------------------------
# Part B — 纯数学函数
# ---------------------------------------------------------------------------


def test_iou_matrix_shape_and_values():
    preds = [(0.0, 2.0), (5.0, 7.0)]
    golds = [(0.0, 2.0), (1.0, 3.0), (5.0, 6.0)]
    m = iou_matrix(preds, golds)
    assert len(m) == 2
    assert len(m[0]) == 3
    # IoU([0,2],[0,2]) = 1.0
    assert m[0][0] == pytest.approx(1.0)
    # IoU([0,2],[1,3]) = 1/3
    assert m[0][1] == pytest.approx(1.0 / 3.0)
    # IoU([5,7],[5,6]) = 1/2
    assert m[1][2] == pytest.approx(0.5)


def test_iou_matrix_empty_inputs():
    assert iou_matrix([], []) == []
    assert iou_matrix([(0.0, 1.0)], []) == [[]]


def test_soda_c_perfect_match():
    preds = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    golds = preds.copy()
    assert soda_c(preds, golds) == pytest.approx(1.0)


def test_soda_c_disjoint():
    preds = [(0.0, 1.0), (1.0, 2.0)]
    golds = [(10.0, 11.0), (11.0, 12.0)]
    assert soda_c(preds, golds) == 0.0


def test_soda_c_partial():
    # 2 preds vs 3 golds，最佳对齐应该把 pred[0] 配 gold[0]、pred[1] 配 gold[2]
    # 各自 IoU = 1.0，总 IoU = 2.0；max(M,N)=3 → SODA_c = 2/3
    preds = [(0.0, 1.0), (5.0, 6.0)]
    golds = [(0.0, 1.0), (2.0, 3.0), (5.0, 6.0)]
    assert soda_c(preds, golds) == pytest.approx(2.0 / 3.0)


def test_soda_c_respects_monotonic_alignment():
    """SODA_c 要求单调对齐：即使 pred[0] 与 gold[1] IoU 更高，
    若那样会破坏 pred[1] 与 gold[0] 的合理配对，DP 会选总分更高的方案。"""
    # 让 pred[0] 与 gold[0] 完美匹配，pred[1] 与 gold[1] 完美匹配
    preds = [(0.0, 1.0), (5.0, 6.0)]
    golds = [(0.0, 1.0), (5.0, 6.0)]
    assert soda_c(preds, golds) == pytest.approx(1.0)
    # 反过来：单调性约束阻止跨过去配对
    preds_swap = [(5.0, 6.0), (0.0, 1.0)]
    # 单调对齐下只能选其中之一对，IoU=1, max=2 → SODA_c=0.5
    assert soda_c(preds_swap, golds) == pytest.approx(0.5)


def test_soda_c_empty_input():
    assert soda_c([], []) == 0.0
    assert soda_c([(0.0, 1.0)], []) == 0.0
    assert soda_c([], [(0.0, 1.0)]) == 0.0


def test_f1_at_iou_perfect():
    preds = [(0.0, 1.0), (1.0, 2.0)]
    golds = preds.copy()
    p, r, f1 = precision_recall_f1_at_iou(preds, golds, threshold=0.5)
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)


def test_f1_at_iou_threshold_filters():
    """阈值 0.7 时，IoU=0.5 的对子不算命中。"""
    preds = [(0.0, 2.0)]  # 与 (1,3) IoU = 1/3
    golds = [(1.0, 3.0)]
    p, r, f1 = precision_recall_f1_at_iou(preds, golds, threshold=0.5)
    assert p == 0.0 and r == 0.0 and f1 == 0.0


def test_f1_at_iou_partial_match():
    """3 preds, 3 golds, 仅 2 对超过阈值。P = R = 2/3。"""
    preds = [(0.0, 1.0), (2.0, 3.0), (10.0, 11.0)]
    golds = [(0.0, 1.0), (2.0, 3.0), (20.0, 21.0)]
    p, r, f1 = precision_recall_f1_at_iou(preds, golds, threshold=0.5)
    assert p == pytest.approx(2.0 / 3.0)
    assert r == pytest.approx(2.0 / 3.0)
    assert f1 == pytest.approx(2.0 / 3.0)


def test_mean_iou_for_matched():
    preds = [(0.0, 2.0), (5.0, 7.0)]
    golds = [(0.0, 2.0), (5.0, 6.0)]
    # 贪心配对：(0,2)-(0,2) IoU=1, (5,7)-(5,6) IoU=0.5 → mean=0.75
    assert mean_iou_for_matched(preds, golds) == pytest.approx(0.75)


def test_mean_iou_for_matched_empty():
    assert mean_iou_for_matched([], []) == 0.0


# ---------------------------------------------------------------------------
# Part B — wrapper 在提供 gold 时返回真实数值
# ---------------------------------------------------------------------------


def test_run_temporal_with_self_as_gold_yields_perfect_scores(caption: CaptionOutput):
    """用 candidate 自身做 gold —— Part B 各指标应达到上限。"""
    tm = run_temporal(caption, gold=caption)
    assert tm.chapter_iou_mean == pytest.approx(1.0)
    assert tm.chapter_f1 == pytest.approx(1.0)
    assert tm.event_iou_mean == pytest.approx(1.0)
    assert tm.soda_c == pytest.approx(1.0)
    assert tm.f1_at_05 == pytest.approx(1.0)
    assert tm.recall_at_thresholds == {"0.3": 1.0, "0.5": 1.0, "0.7": 1.0}
    assert tm.precision_at_thresholds == {"0.3": 1.0, "0.5": 1.0, "0.7": 1.0}
    assert tm.acc_gqa is None  # 留待 gold QA 集到位
