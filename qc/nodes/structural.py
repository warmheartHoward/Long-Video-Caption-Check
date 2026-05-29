"""Stage 1 — 结构校验（reference-free）。

评估目标：硬约束校验，不依赖任何外部数据或 LLM。
参考论文：无（工程层校验）。
产出指标：StructuralResult { passed: bool, violations: list[Violation] }
是否需要 gold：否。

校验项一览：
1. 顶层字段完整：video_path / video_summary / chapters 非空。
2. chapter 时间戳格式合法（能被 parse_timestamp 解析）。
3. chapter 首尾相连：``chapters[i+1].start_time == chapters[i].end_time``（允许 1ms 误差）。
4. 章节覆盖完整：``chapters[0].start_time == [00:00:00.000]``。
5. event 时间戳合法 + event 间首尾相连 + 章内首尾 event 与 chapter 边界对齐。
6. event 必填字段非空：step1 / step3（step2 允许为空字符串但不允许缺字段）。
7. ``key_frame_times`` 在 event 时间范围内（允许 1ms 误差）。
8. ``characters_in_event`` 中角色代号（``[名称]`` 形式）在 step3 中实际出现。

定位约定：
- chapter 级违规：``location = {"chapter_id": ch_id}``
- event 级违规：``location = {"chapter_id": ch_id, "event_id": ev_id}``
- video 级违规：``location = {}``
"""

from __future__ import annotations

from typing import Iterable

from qc.models import CaptionOutput, CharacterAppearance, StructuralResult, Violation
from qc.utils import approx_equal, parse_timestamp


# 时间戳允许的误差（秒）。打标输出会有 ms 级浮点误差，1ms 是合理上限。
_TS_TOL = 1e-3


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _try_parse(ts: str) -> tuple[float | None, str | None]:
    """尝试解析时间戳。成功返回 (sec, None)，失败返回 (None, error_message)。"""
    try:
        return parse_timestamp(ts), None
    except (ValueError, TypeError) as e:
        return None, str(e)


def _v(level: str, type_: str, location: dict, message: str) -> Violation:
    return Violation(level=level, type=type_, location=location, message=message)


# ---------------------------------------------------------------------------
# 各校验项
# ---------------------------------------------------------------------------


def _check_top_level(co: CaptionOutput) -> list[Violation]:
    out: list[Violation] = []
    if not co.video_path:
        out.append(_v("video", "missing_field", {}, "video_path 为空"))
    if not co.video_summary:
        out.append(_v("video", "missing_field", {}, "video_summary 为空"))
    if not co.chapters:
        out.append(_v("video", "missing_field", {}, "chapters 列表为空"))
    return out


def _check_chapter_timestamps(co: CaptionOutput) -> list[Violation]:
    """章节级时间戳：格式合法 + 起点 0 + 首尾相连 + start<end。"""
    out: list[Violation] = []
    if not co.chapters:
        return out

    # 4. 首章从 [00:00:00.000] 开始
    ch0 = co.chapters[0]
    s0, err = _try_parse(ch0.start_time)
    if err is not None:
        out.append(
            _v("chapter", "bad_timestamp", {"chapter_id": ch0.chapter_id},
               f"start_time 不合法: {ch0.start_time!r} ({err})")
        )
    elif s0 is not None and not approx_equal(s0, 0.0, _TS_TOL):
        out.append(
            _v("chapter", "coverage_gap", {"chapter_id": ch0.chapter_id},
               f"首章 start_time={ch0.start_time} 不等于 [00:00:00.000]")
        )

    prev_end: float | None = None
    prev_id: str | None = None
    for ch in co.chapters:
        s, err_s = _try_parse(ch.start_time)
        e, err_e = _try_parse(ch.end_time)
        if err_s:
            out.append(_v("chapter", "bad_timestamp", {"chapter_id": ch.chapter_id},
                          f"start_time 不合法: {ch.start_time!r}"))
        if err_e:
            out.append(_v("chapter", "bad_timestamp", {"chapter_id": ch.chapter_id},
                          f"end_time 不合法: {ch.end_time!r}"))
        if s is not None and e is not None and not (e > s):
            out.append(_v("chapter", "bad_timestamp", {"chapter_id": ch.chapter_id},
                          f"end_time ({ch.end_time}) <= start_time ({ch.start_time})"))

        # 3. 首尾相连
        if prev_end is not None and s is not None:
            if not approx_equal(prev_end, s, _TS_TOL):
                diff = s - prev_end
                vtype = "overlap" if diff < 0 else "gap"
                out.append(_v(
                    "chapter", vtype,
                    {"chapter_id": ch.chapter_id, "prev_chapter_id": prev_id},
                    f"与上一章衔接异常: prev_end={prev_end:.3f}s, this_start={s:.3f}s, 差 {diff*1000:.1f}ms",
                ))
        prev_end = e
        prev_id = ch.chapter_id

    return out


def _check_event_timestamps(co: CaptionOutput) -> list[Violation]:
    """事件级时间戳：格式合法 + start<end + 章内连续 + 与 chapter 边界对齐。"""
    out: list[Violation] = []
    for ch in co.chapters:
        if not ch.events:
            out.append(_v("chapter", "missing_field", {"chapter_id": ch.chapter_id},
                          "章内 events 列表为空"))
            continue

        ch_s, _ = _try_parse(ch.start_time)
        ch_e, _ = _try_parse(ch.end_time)

        prev_end: float | None = None
        prev_id: str | None = None
        for ev in ch.events:
            loc = {"chapter_id": ch.chapter_id, "event_id": ev.event_id}
            s, err_s = _try_parse(ev.start_time)
            e, err_e = _try_parse(ev.end_time)
            if err_s:
                out.append(_v("event", "bad_timestamp", loc,
                              f"start_time 不合法: {ev.start_time!r}"))
            if err_e:
                out.append(_v("event", "bad_timestamp", loc,
                              f"end_time 不合法: {ev.end_time!r}"))
            if s is not None and e is not None and not (e > s):
                out.append(_v("event", "bad_timestamp", loc,
                              f"end_time ({ev.end_time}) <= start_time ({ev.start_time})"))

            if prev_end is not None and s is not None:
                if not approx_equal(prev_end, s, _TS_TOL):
                    diff = s - prev_end
                    vtype = "overlap" if diff < 0 else "gap"
                    out.append(_v(
                        "event", vtype,
                        {"chapter_id": ch.chapter_id, "event_id": ev.event_id,
                         "prev_event_id": prev_id},
                        f"与上一 event 衔接异常: prev_end={prev_end:.3f}s, this_start={s:.3f}s, "
                        f"差 {diff*1000:.1f}ms",
                    ))

            prev_end = e
            prev_id = ev.event_id

        # 首尾对齐
        first = ch.events[0]
        last = ch.events[-1]
        f_s, _ = _try_parse(first.start_time)
        l_e, _ = _try_parse(last.end_time)
        if ch_s is not None and f_s is not None and not approx_equal(ch_s, f_s, _TS_TOL):
            out.append(_v(
                "event", "boundary_misalign",
                {"chapter_id": ch.chapter_id, "event_id": first.event_id},
                f"首 event start={first.start_time} 与 chapter start={ch.start_time} 不对齐",
            ))
        if ch_e is not None and l_e is not None and not approx_equal(ch_e, l_e, _TS_TOL):
            out.append(_v(
                "event", "boundary_misalign",
                {"chapter_id": ch.chapter_id, "event_id": last.event_id},
                f"末 event end={last.end_time} 与 chapter end={ch.end_time} 不对齐",
            ))

    return out


def _check_event_fields(co: CaptionOutput) -> list[Violation]:
    """event 必填字段：step1 / step3 非空。step2 允许空字符串但不允许缺字段。"""
    out: list[Violation] = []
    for ch in co.chapters:
        for ev in ch.events:
            loc = {"chapter_id": ch.chapter_id, "event_id": ev.event_id}
            if not ev.event_id:
                out.append(_v("event", "missing_field", loc, "event_id 为空"))
            if not ev.step1_objective_visual.strip():
                out.append(_v("event", "missing_field", loc, "step1_objective_visual 为空"))
            if not ev.step3_synthesized_dense_caption.strip():
                out.append(_v("event", "missing_field", loc, "step3_synthesized_dense_caption 为空"))
    return out


def _check_keyframe_in_range(co: CaptionOutput) -> list[Violation]:
    out: list[Violation] = []
    for ch in co.chapters:
        for ev in ch.events:
            s, _ = _try_parse(ev.start_time)
            e, _ = _try_parse(ev.end_time)
            if s is None or e is None:
                continue
            for kft in ev.key_frame_times:
                t, err = _try_parse(kft)
                loc = {"chapter_id": ch.chapter_id, "event_id": ev.event_id, "key_frame_time": kft}
                if err:
                    out.append(_v("event", "bad_timestamp", loc,
                                  f"key_frame_time 不合法: {kft!r}"))
                    continue
                if t is None:
                    continue
                if not (s - _TS_TOL <= t <= e + _TS_TOL):
                    out.append(_v(
                        "event", "keyframe_out_of_range", loc,
                        f"key_frame_time {kft} 不在 event 范围 [{ev.start_time}, {ev.end_time}]",
                    ))
    return out


def _check_character_mentions(co: CaptionOutput) -> list[Violation]:
    """characters_in_event 中代号必须在 step3 中实际出现。

    采用宽松匹配：只要角色 name（如 "[条纹衫女子]"）作为子串出现在 step3 即可。
    name 不带方括号或空 name 跳过本项检查。
    """
    out: list[Violation] = []
    for ch in co.chapters:
        for ev in ch.events:
            if not ev.characters_in_event:
                continue
            step3 = ev.step3_synthesized_dense_caption
            for c in ev.characters_in_event:
                if not isinstance(c, CharacterAppearance):
                    continue
                name = c.name.strip()
                if not name:
                    continue
                if name not in step3:
                    out.append(_v(
                        "event", "character_not_in_step3",
                        {"chapter_id": ch.chapter_id, "event_id": ev.event_id, "character": name},
                        f"角色 {name} 在 characters_in_event 中注册，但未出现在 step3",
                    ))
    return out


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------


def run_structural(co: CaptionOutput) -> StructuralResult:
    """对一份候选打标做完整结构校验。

    返回的 StructuralResult.passed = True 当且仅当所有校验项都通过。
    violations 列表按校验项顺序收集，便于 UI 分组展示。
    """
    violations: list[Violation] = []
    violations.extend(_check_top_level(co))
    violations.extend(_check_chapter_timestamps(co))
    violations.extend(_check_event_timestamps(co))
    violations.extend(_check_event_fields(co))
    violations.extend(_check_keyframe_in_range(co))
    violations.extend(_check_character_mentions(co))

    return StructuralResult(passed=len(violations) == 0, violations=violations)


def summarize_violations(violations: Iterable[Violation]) -> dict[str, int]:
    """按 type 统计违规数量，便于报告生成。"""
    counts: dict[str, int] = {}
    for v in violations:
        counts[v.type] = counts.get(v.type, 0) + 1
    return counts
