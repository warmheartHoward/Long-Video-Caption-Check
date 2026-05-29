"""数据模型层。

定义评估管线全部 Pydantic 模型：
- 输入：CaptionOutput / Chapter / Event / VideoResource
- 各节点产出：StructuralResult / TemporalMetrics / FactualMetrics / CausalMetrics /
              NarrativeMetrics / CrossChapterMetrics / EntityMetrics
- 顶层报告：FullEvalReport

约定：
- 时间戳：解析后统一为 float 秒数（仅 IO 用 "[HH:MM:SS.fff]" 字符串）。
- 所有 *Metrics 模型的指标字段都允许 None：表示该指标因 gold 缺失等原因未计算。
  aggregate 时会跳过 None 字段。
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 输入数据模型
# ---------------------------------------------------------------------------


class CharacterAppearance(BaseModel):
    """事件内的单个角色登记。

    实际数据格式为 ``{"name": "[角色代号]", "desc": "外观描述..."}``。
    name 用形如 ``[条纹衫女子]`` 的代号，便于跨 event 追踪同一角色。
    """

    model_config = ConfigDict(extra="allow")

    name: str
    desc: str = ""


class Event(BaseModel):
    """单个事件（最细粒度）。

    时间戳字段保持字符串形式，便于忠实存储原始打标输出。
    解析为秒由 utils.parse_timestamp 完成。
    """

    model_config = ConfigDict(extra="allow")

    event_id: str
    start_time: str
    end_time: str
    step1_objective_visual: str = ""
    step2_contextual_reasoning: str = ""
    step3_synthesized_dense_caption: str = ""
    key_frame_times: list[str] = Field(default_factory=list)
    frame_caption: str = ""
    final_caption: str = ""
    characters_in_event: list[CharacterAppearance] = Field(default_factory=list)


class Chapter(BaseModel):
    """章节，包含若干 events。"""

    model_config = ConfigDict(extra="allow")

    chapter_id: str
    title: str = ""
    chapter_summary: str = ""
    start_time: str
    end_time: str
    events: list[Event] = Field(default_factory=list)


class CaptionOutput(BaseModel):
    """完整打标输出（顶层 schema）。"""

    model_config = ConfigDict(extra="allow")

    video_path: str = ""
    video_summary: str = ""
    chapters: list[Chapter] = Field(default_factory=list)


class VideoResource(BaseModel):
    """指向真实视频的资源句柄。

    本阶段仅需要路径与抽帧目录两者之一即可；
    具体抽帧逻辑由 utils.slice_frames_by_time 决定。
    """

    video_path: Optional[str] = None
    frames_dir: Optional[str] = None
    fps: Optional[float] = None


# ---------------------------------------------------------------------------
# 各节点产出
# ---------------------------------------------------------------------------


class Violation(BaseModel):
    """结构校验的单条违规。"""

    level: str  # "video" / "chapter" / "event"
    type: str  # "missing_field" / "bad_timestamp" / "gap" / "overlap" / ...
    location: dict[str, Any]  # 至少包含 chapter_id / event_id（如适用）
    message: str


class StructuralResult(BaseModel):
    """Stage 1 结构校验结果（reference-free）。"""

    passed: bool
    violations: list[Violation] = Field(default_factory=list)


class TemporalMetrics(BaseModel):
    """Stage 2a 时序指标。

    Part A（reference-free）必算；
    Part B（need gold）允许 None，gold 缺失时跳过。
    """

    # ---- Part A: reference-free ----
    event_duration_stats: dict[str, float] = Field(default_factory=dict)
    micro_segmentation_ratio: float = 0.0
    long_event_ratio: float = 0.0
    chapter_event_count_stats: dict[str, float] = Field(default_factory=dict)
    coverage_ratio: float = 0.0
    keyframe_density: float = 0.0

    # ---- Part B: need gold ----
    chapter_iou_mean: Optional[float] = None
    chapter_f1: Optional[float] = None
    event_iou_mean: Optional[float] = None
    soda_c: Optional[float] = None
    f1_at_05: Optional[float] = None
    recall_at_thresholds: Optional[dict[str, float]] = None
    precision_at_thresholds: Optional[dict[str, float]] = None
    acc_gqa: Optional[float] = None


class FactualMetrics(BaseModel):
    """Stage 2b 局部事实指标。"""

    # ---- Reference-free ----
    IR: Optional[float] = None
    frame_caption_consistency: Optional[float] = None
    final_caption_quality: Optional[float] = None
    step1_step3_consistency: Optional[float] = None

    # ---- Need gold ----
    AR: Optional[float] = None
    CR: Optional[float] = None
    hallucination_rate: Optional[float] = None  # ARGUS
    omission_rate: Optional[float] = None  # ARGUS

    per_event_breakdown: list[dict[str, Any]] = Field(default_factory=list)


class CausalMetrics(BaseModel):
    """Stage 2c 因果扎根指标（reference-free）。"""

    physical_score: Optional[float] = None
    motivational_score: Optional[float] = None
    psychological_score: Optional[float] = None
    groundedness: Optional[float] = None
    closed_vocabulary_violations: list[dict[str, Any]] = Field(default_factory=list)
    overspeculation_flags: list[dict[str, Any]] = Field(default_factory=list)
    per_event_flags: list[dict[str, Any]] = Field(default_factory=list)


class NarrativeMetrics(BaseModel):
    """Stage 3a 章节叙事指标。

    reference-free 部分：chapter_summary 与其内部 events 一致性。
    NarrLV 三指标需要 gold，置 Optional。
    """

    chapter_summary_consistency: Optional[float] = None  # reference-free

    # NarrLV (need gold)
    element_fidelity: Optional[float] = None
    unit_coverage: Optional[float] = None
    unit_coherence: Optional[float] = None


class CrossChapterMetrics(BaseModel):
    """Stage 3b 跨章节衔接指标（reference-free）。"""

    video_summary_coverage: Optional[float] = None
    transition_quality: Optional[float] = None
    theme_consistency: Optional[float] = None


class EntityMetrics(BaseModel):
    """Stage 3c 实体追踪指标（reference-free）。

    当前数据 characters_in_event 为空，本结构先占位。
    """

    cross_event_consistency: Optional[float] = None
    registration_coverage: Optional[float] = None
    issues: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 顶层报告
# ---------------------------------------------------------------------------


class EvalMode(BaseModel):
    """评估模式标记。"""

    has_gold: bool
    label: str  # "Reference-Free" / "Reference-Based (full)"


class StageScore(BaseModel):
    """单个阶段的独立打分视图。

    config.stages.<name>.show_in_report=true 时该结构会渲染到报告顶部。
    enabled=false 或所有指标 None 时，score/passed 都置 None，并在 skipped_reason 标注原因。
    """

    score: Optional[float] = None
    passed: Optional[bool] = None
    enabled: bool = True
    skipped_reason: Optional[str] = None   # "disabled" / "no_gold" / "no_data" / ...
    failure_count: int = 0                 # 该阶段产生的失败案例数（如违规数 / 低分 event 数）
    detail_path: Optional[str] = None      # 若 report.per_stage_json=true，单独 json 输出路径


class AggregateScore(BaseModel):
    """综合评分。

    - total：所有 enabled 阶段加权后的总分（按 config.weights）。
    - by_stage：每个阶段独立得分，供 per-stage 视图使用。
    - by_layer：保留旧字段，等于把 by_stage 的 score 字段抽出来扁平化（向后兼容）。
    """

    total: Optional[float] = None
    by_stage: dict[str, StageScore] = Field(default_factory=dict)
    by_layer: dict[str, Optional[float]] = Field(default_factory=dict)
    skipped_metrics: list[str] = Field(default_factory=list)
    weakest_dimensions: list[str] = Field(default_factory=list)
    diagnosis: str = ""


class FullEvalReport(BaseModel):
    """评估管线最终产物。"""

    mode: EvalMode
    structural: StructuralResult
    temporal: TemporalMetrics = Field(default_factory=TemporalMetrics)
    factual: FactualMetrics = Field(default_factory=FactualMetrics)
    causal: CausalMetrics = Field(default_factory=CausalMetrics)
    narrative: NarrativeMetrics = Field(default_factory=NarrativeMetrics)
    cross_chapter: CrossChapterMetrics = Field(default_factory=CrossChapterMetrics)
    entity: EntityMetrics = Field(default_factory=EntityMetrics)
    aggregate: AggregateScore = Field(default_factory=AggregateScore)
    meta: dict[str, Any] = Field(default_factory=dict)
