"""Stage 2a — 时序指标。

评估目标：评估事件切分的"形状"（reference-free）和事件 / 章节边界的"准确性"（need gold）。
参考论文：
- SODA: SODA: Story Oriented Dense video Annotations (Aafaq et al., 2020)
- ActivityNet Captions: Dense-Captioning Events in Videos (Krishna et al., 2017)

产出指标：见 qc.models.TemporalMetrics。

是否需要 gold：
- Part A 完全不需要 gold；
- Part B 全部需要 gold——本阶段实现纯数学函数（iou_matrix / soda_c / f1_at_iou），
  上层 wrapper 在 gold is None 时返回 None。
"""

from __future__ import annotations

from typing import Iterable, Optional

from qc.models import CaptionOutput, Event, TemporalMetrics
from qc.utils import iou_interval, parse_timestamp, safe_div, stat_summary


# ---------------------------------------------------------------------------
# 工具：从模型抽出秒级区间列表
# ---------------------------------------------------------------------------


def _chapter_intervals(co: CaptionOutput) -> list[tuple[float, float]]:
    out = []
    for ch in co.chapters:
        try:
            out.append((parse_timestamp(ch.start_time), parse_timestamp(ch.end_time)))
        except ValueError:
            continue
    return out


def _event_intervals(co: CaptionOutput) -> list[tuple[float, float]]:
    out = []
    for ch in co.chapters:
        for ev in ch.events:
            try:
                out.append((parse_timestamp(ev.start_time), parse_timestamp(ev.end_time)))
            except ValueError:
                continue
    return out


def _event_durations(events: Iterable[Event]) -> list[float]:
    out = []
    for ev in events:
        try:
            out.append(parse_timestamp(ev.end_time) - parse_timestamp(ev.start_time))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# Part A — reference-free 指标
# ---------------------------------------------------------------------------


def _chapter_coverage_ratio(co: CaptionOutput) -> float:
    """sum(event durations) / sum(chapter durations)。完美时为 1.0。"""
    total_ch_dur = 0.0
    total_ev_dur = 0.0
    for ch in co.chapters:
        try:
            total_ch_dur += parse_timestamp(ch.end_time) - parse_timestamp(ch.start_time)
        except ValueError:
            continue
        total_ev_dur += sum(_event_durations(ch.events))
    return safe_div(total_ev_dur, total_ch_dur, default=0.0)


def _keyframe_density(co: CaptionOutput) -> float:
    """全片平均 key_frame_times 密度 = 总 KFT 数 / 总 event 时长（秒）。"""
    total_kft = 0
    total_dur = 0.0
    for ch in co.chapters:
        for ev in ch.events:
            total_kft += len(ev.key_frame_times)
            try:
                total_dur += parse_timestamp(ev.end_time) - parse_timestamp(ev.start_time)
            except ValueError:
                pass
    return safe_div(float(total_kft), total_dur, default=0.0)


def compute_reference_free(co: CaptionOutput, *, micro_thresh: float = 3.0,
                           long_thresh: float = 60.0) -> dict:
    """计算 Part A 全部 reference-free 指标，返回 dict 供 TemporalMetrics 装载。

    阈值由调用方传入，默认与 default.yaml 一致。
    """
    durations = []
    chapter_event_counts = []
    for ch in co.chapters:
        chapter_event_counts.append(float(len(ch.events)))
        durations.extend(_event_durations(ch.events))

    n = len(durations)
    micro_ratio = safe_div(sum(1 for d in durations if d < micro_thresh), n, default=0.0)
    long_ratio = safe_div(sum(1 for d in durations if d > long_thresh), n, default=0.0)

    return {
        "event_duration_stats": stat_summary(durations),
        "micro_segmentation_ratio": micro_ratio,
        "long_event_ratio": long_ratio,
        "chapter_event_count_stats": stat_summary(chapter_event_counts),
        "coverage_ratio": _chapter_coverage_ratio(co),
        "keyframe_density": _keyframe_density(co),
    }


# ---------------------------------------------------------------------------
# Part B — 纯数学函数（不依赖 gold，gold 到位即可调用）
# ---------------------------------------------------------------------------


def iou_matrix(
    preds: list[tuple[float, float]],
    golds: list[tuple[float, float]],
) -> list[list[float]]:
    """返回 |preds| x |golds| 的 IoU 矩阵。空输入返回空矩阵。"""
    return [[iou_interval(p, g) for g in golds] for p in preds]


def soda_c(
    preds: list[tuple[float, float]],
    golds: list[tuple[float, float]],
) -> float:
    """SODA_c：单调 1-to-1 对齐下的最大总 IoU / max(|preds|, |golds|)。

    DP:
        dp[i][j] = max(
            dp[i-1][j-1] + iou(p_i, g_j),  # 配对
            dp[i-1][j],                    # 跳过 pred_i
            dp[i][j-1],                    # 跳过 gold_j
        )
    最终 SODA_c = dp[M][N] / max(M, N)。
    """
    M, N = len(preds), len(golds)
    if M == 0 or N == 0:
        return 0.0

    iou = iou_matrix(preds, golds)
    # 用滚动数组以省内存（这里输入规模通常很小，不强求）
    dp = [[0.0] * (N + 1) for _ in range(M + 1)]
    for i in range(1, M + 1):
        for j in range(1, N + 1):
            dp[i][j] = max(
                dp[i - 1][j - 1] + iou[i - 1][j - 1],
                dp[i - 1][j],
                dp[i][j - 1],
            )
    return dp[M][N] / float(max(M, N))


def precision_recall_f1_at_iou(
    preds: list[tuple[float, float]],
    golds: list[tuple[float, float]],
    threshold: float,
) -> tuple[float, float, float]:
    """在给定 IoU 阈值下计算 P / R / F1。

    匹配策略：贪心 1-to-1——按 IoU 降序遍历所有 (pred, gold) 配对，
    若双方都未被占用且 IoU >= threshold 则视为命中。
    """
    M, N = len(preds), len(golds)
    if M == 0 and N == 0:
        return 0.0, 0.0, 0.0
    if M == 0:
        return 0.0, 0.0, 0.0
    if N == 0:
        return 0.0, 0.0, 0.0

    iou = iou_matrix(preds, golds)
    pairs = [
        (iou[i][j], i, j)
        for i in range(M)
        for j in range(N)
        if iou[i][j] >= threshold
    ]
    pairs.sort(key=lambda x: -x[0])

    used_pred = [False] * M
    used_gold = [False] * N
    tp = 0
    for _, i, j in pairs:
        if not used_pred[i] and not used_gold[j]:
            used_pred[i] = True
            used_gold[j] = True
            tp += 1
    p = safe_div(tp, M, 0.0)
    r = safe_div(tp, N, 0.0)
    f1 = safe_div(2 * p * r, p + r, 0.0)
    return p, r, f1


def mean_iou_for_matched(
    preds: list[tuple[float, float]],
    golds: list[tuple[float, float]],
    threshold: float = 0.0,
) -> float:
    """计算匹配上的对子的平均 IoU。threshold=0 时退化为"贪心最大匹配的平均 IoU"。

    用作 chapter_iou_mean / event_iou_mean 的底层实现。
    """
    M, N = len(preds), len(golds)
    if M == 0 or N == 0:
        return 0.0
    iou = iou_matrix(preds, golds)
    pairs = [(iou[i][j], i, j) for i in range(M) for j in range(N)]
    pairs.sort(key=lambda x: -x[0])
    used_pred = [False] * M
    used_gold = [False] * N
    matched_ious: list[float] = []
    for val, i, j in pairs:
        if val < threshold:
            break
        if not used_pred[i] and not used_gold[j]:
            used_pred[i] = True
            used_gold[j] = True
            matched_ious.append(val)
    if not matched_ious:
        return 0.0
    return sum(matched_ious) / len(matched_ious)


# ---------------------------------------------------------------------------
# 顶层入口：组装 TemporalMetrics
# ---------------------------------------------------------------------------


def run_temporal(
    candidate: CaptionOutput,
    gold: Optional[CaptionOutput] = None,
    *,
    micro_thresh: float = 3.0,
    long_thresh: float = 60.0,
    iou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> TemporalMetrics:
    """计算 Stage 2a 全部指标。

    - Part A 必定计算（reference-free）。
    - Part B 仅当 gold 提供时计算；否则相应字段为 None。
    """
    part_a = compute_reference_free(
        candidate,
        micro_thresh=micro_thresh,
        long_thresh=long_thresh,
    )

    tm = TemporalMetrics(**part_a)

    if gold is None:
        # TODO: 等 gold 数据就绪 —— 下方字段保持 None，由 gold 到位后填充。
        return tm

    # ---- Part B: need gold ----
    pred_ch = _chapter_intervals(candidate)
    gold_ch = _chapter_intervals(gold)
    pred_ev = _event_intervals(candidate)
    gold_ev = _event_intervals(gold)

    tm.chapter_iou_mean = mean_iou_for_matched(pred_ch, gold_ch)
    _, _, ch_f1 = precision_recall_f1_at_iou(pred_ch, gold_ch, threshold=0.5)
    tm.chapter_f1 = ch_f1

    tm.event_iou_mean = mean_iou_for_matched(pred_ev, gold_ev)
    tm.soda_c = soda_c(pred_ev, gold_ev)
    _, _, ev_f1 = precision_recall_f1_at_iou(pred_ev, gold_ev, threshold=0.5)
    tm.f1_at_05 = ev_f1

    recall_at = {}
    precision_at = {}
    for thr in iou_thresholds:
        p, r, _ = precision_recall_f1_at_iou(pred_ev, gold_ev, threshold=thr)
        precision_at[f"{thr}"] = p
        recall_at[f"{thr}"] = r
    tm.precision_at_thresholds = precision_at
    tm.recall_at_thresholds = recall_at

    # Acc@GQA 是问答级正确率，需要 gold QA 集，与本节点其他指标耦合度低；
    # 留 None 等 gold 与 QA 集同时就绪后再补。
    tm.acc_gqa = None

    return tm
