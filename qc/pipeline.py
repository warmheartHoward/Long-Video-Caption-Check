"""主入口：编排各阶段、组装 FullEvalReport。

设计要点：
- async 入口 ``run_evaluation``，便于 LLM-heavy 阶段并行（当前 Phase 1-4 还未引入 LLM 节点）。
- ``gold=None`` 完全合法：所有 reference-based 指标置 None，aggregate 时跳过。
- 每个阶段都受 ``config.stages.<name>.enabled`` 控制；禁用的阶段不运行，
  其 StageScore.skipped_reason="disabled"。
- 报告输出（写盘）由调用方决定（CLI 在 ``cli.py`` 里做）；本模块只产 ``FullEvalReport``。
"""

from __future__ import annotations

from typing import Any, Optional

from qc.models import (
    AggregateScore,
    CaptionOutput,
    CausalMetrics,
    CrossChapterMetrics,
    EntityMetrics,
    EvalMode,
    FactualMetrics,
    FullEvalReport,
    NarrativeMetrics,
    StageScore,
    StructuralResult,
    TemporalMetrics,
    VideoResource,
)
from qc.nodes.structural import run_structural
from qc.nodes.temporal import run_temporal


# ---------------------------------------------------------------------------
# 配置读取助手
# ---------------------------------------------------------------------------


def _stage_enabled(config: dict, name: str) -> bool:
    return bool(((config.get("stages") or {}).get(name) or {}).get("enabled", True))


def _stage_threshold(config: dict, name: str, default: float = 0.7) -> float:
    return float(((config.get("stages") or {}).get(name) or {}).get("pass_threshold", default))


# ---------------------------------------------------------------------------
# 单阶段打分（把各阶段 metrics 转换成 0-1 标量）
# ---------------------------------------------------------------------------


def _structural_score(res: StructuralResult) -> float:
    """结构校验：硬约束。passed=True → 1.0；否则 0.0。"""
    return 1.0 if res.passed else 0.0


def _temporal_score(tm: TemporalMetrics) -> Optional[float]:
    """临时打分逻辑：先用 Part A 几个直观指标的加权和。

    分项：
    - coverage_ratio 越接近 1 越好
    - micro_segmentation_ratio 越低越好（用 1 - x）
    - long_event_ratio 越低越好（用 1 - x）
    - keyframe_density 不作为打分，仅参考

    Part B 存在时再叠加 SODA_c 等；当前实现里 SODA_c 等只在 gold 提供时不为 None。
    Phase 8 会替换为更系统的打分逻辑——此处仅为让 CLI 出"看得见的数字"。
    """
    parts: list[float] = []
    parts.append(min(tm.coverage_ratio, 1.0))                # 0..1
    parts.append(max(0.0, 1.0 - tm.micro_segmentation_ratio))
    parts.append(max(0.0, 1.0 - tm.long_event_ratio))
    if tm.soda_c is not None:
        parts.append(tm.soda_c)
    if tm.f1_at_05 is not None:
        parts.append(tm.f1_at_05)
    if not parts:
        return None
    return sum(parts) / len(parts)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


async def run_evaluation(
    candidate: CaptionOutput,
    gold: Optional[CaptionOutput],
    video_resource: VideoResource,
    config: dict,
) -> FullEvalReport:
    """运行完整评估管线，返回 FullEvalReport。

    本阶段（Phase 1-4）已实装：
    - structural（Stage 1）
    - temporal Part A（Stage 2a reference-free）
    - temporal Part B 仅当 gold 提供时计算

    其余阶段：仅占位，StageScore.skipped_reason="not_implemented"。
    """
    mode = EvalMode(
        has_gold=gold is not None,
        label="Reference-Based (full)" if gold is not None else "Reference-Free",
    )

    # ---- Stage 1: structural ----
    structural_result = (
        run_structural(candidate)
        if _stage_enabled(config, "structural")
        else StructuralResult(passed=True)  # 跳过时不阻断
    )

    by_stage: dict[str, StageScore] = {}

    if _stage_enabled(config, "structural"):
        s_score = _structural_score(structural_result)
        by_stage["structural"] = StageScore(
            score=s_score,
            passed=s_score >= _stage_threshold(config, "structural", 1.0),
            enabled=True,
            failure_count=len(structural_result.violations),
        )
    else:
        by_stage["structural"] = StageScore(enabled=False, skipped_reason="disabled")

    # ---- Stage 2a: temporal ----
    temporal_metrics = TemporalMetrics()
    if _stage_enabled(config, "temporal"):
        t_cfg = config.get("temporal", {}) or {}
        temporal_metrics = run_temporal(
            candidate,
            gold=gold,
            micro_thresh=t_cfg.get("micro_segmentation_threshold_sec", 3.0),
            long_thresh=t_cfg.get("long_event_threshold_sec", 60.0),
        )
        t_score = _temporal_score(temporal_metrics)
        by_stage["temporal"] = StageScore(
            score=t_score,
            passed=(t_score is not None and t_score >= _stage_threshold(config, "temporal")),
            enabled=True,
        )
    else:
        by_stage["temporal"] = StageScore(enabled=False, skipped_reason="disabled")

    # ---- 其余阶段占位 ----
    for name in ("factual", "causal", "narrative", "cross_chapter", "entity"):
        if _stage_enabled(config, name):
            by_stage[name] = StageScore(
                enabled=True,
                skipped_reason="not_implemented",
            )
        else:
            by_stage[name] = StageScore(enabled=False, skipped_reason="disabled")

    # ---- aggregate ----
    aggregate = _aggregate(by_stage, gold_present=gold is not None)

    return FullEvalReport(
        mode=mode,
        structural=structural_result,
        temporal=temporal_metrics,
        factual=FactualMetrics(),
        causal=CausalMetrics(),
        narrative=NarrativeMetrics(),
        cross_chapter=CrossChapterMetrics(),
        entity=EntityMetrics(),
        aggregate=aggregate,
        meta={
            "video_path": video_resource.video_path or candidate.video_path,
            "phase": "1-4 (structural + temporal Part A)",
        },
    )


# ---------------------------------------------------------------------------
# 简单聚合：当前只对有实际 score 的阶段做等权平均；
# Phase 8 会替换为配置驱动的加权 + 权重均摊。
# ---------------------------------------------------------------------------


def _aggregate(by_stage: dict[str, StageScore], *, gold_present: bool) -> AggregateScore:
    scored = {n: s for n, s in by_stage.items() if s.score is not None}
    skipped = [n for n, s in by_stage.items() if s.score is None]

    total: Optional[float] = None
    if scored:
        total = sum(s.score for s in scored.values()) / len(scored)  # type: ignore[arg-type]

    weakest = sorted(
        ((n, s.score) for n, s in scored.items()),
        key=lambda x: x[1],  # type: ignore[arg-type,return-value]
    )
    weakest_names = [n for n, _ in weakest[:3]]

    return AggregateScore(
        total=total,
        by_stage=by_stage,
        by_layer={n: s.score for n, s in by_stage.items()},
        skipped_metrics=skipped,
        weakest_dimensions=weakest_names,
        diagnosis=(
            f"当前已实装 {len(scored)} 个阶段；"
            f"剩余 {len(skipped)} 个阶段未运行（{', '.join(skipped) or 'none'}）。"
            + (" 无 gold 模式：所有 reference-based 指标未计算。" if not gold_present else "")
        ),
    )
