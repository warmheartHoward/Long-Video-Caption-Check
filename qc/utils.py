"""通用工具函数：时间戳解析、区间运算、抽帧选择。

约定：
- 输入字符串格式：``"[HH:MM:SS.fff]"``，例如 ``"[00:01:33.500]"``。
- 解析后统一使用 float 秒数。
- IoU / 覆盖率等运算均针对闭区间 ``(start, end)``，要求 ``end > start``。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from qc.models import CaptionOutput

# 形如 "[HH:MM:SS.fff]" 或 "HH:MM:SS.fff" 都允许。
_TIMESTAMP_RE = re.compile(
    r"^\[?(?P<h>\d{1,2}):(?P<m>\d{1,2}):(?P<s>\d{1,2}(?:\.\d+)?)\]?$"
)


def parse_timestamp(ts: str) -> float:
    """把 ``"[HH:MM:SS.fff]"`` 解析为秒数（float）。

    例：``parse_timestamp("[00:01:33.500]") == 93.5``。
    不合法输入抛 ``ValueError``。
    """
    if ts is None:
        raise ValueError("timestamp is None")
    s = ts.strip()
    m = _TIMESTAMP_RE.match(s)
    if m is None:
        raise ValueError(f"invalid timestamp format: {ts!r}")
    h = int(m.group("h"))
    mi = int(m.group("m"))
    sec = float(m.group("s"))
    if mi >= 60 or sec >= 60.0:
        raise ValueError(f"timestamp field out of range: {ts!r}")
    return h * 3600.0 + mi * 60.0 + sec


def format_timestamp(sec: float, brackets: bool = True) -> str:
    """把秒数格式化为 ``"[HH:MM:SS.fff]"``。"""
    if sec < 0:
        raise ValueError(f"negative seconds: {sec}")
    total_ms = int(round(sec * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    body = f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"[{body}]" if brackets else body


def iou_interval(a: tuple[float, float], b: tuple[float, float]) -> float:
    """计算两个一维区间的 IoU。

    输入要求 ``a[1] >= a[0]`` 且 ``b[1] >= b[0]``。
    若并集长度为 0（两个退化点），返回 0.0。
    """
    a0, a1 = a
    b0, b1 = b
    if a1 < a0 or b1 < b0:
        raise ValueError(f"reversed interval: a={a}, b={b}")
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    if union <= 0:
        return 0.0
    return inter / union


def interval_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """返回两区间交集长度（秒）。"""
    a0, a1 = a
    b0, b1 = b
    return max(0.0, min(a1, b1) - max(a0, b0))


def approx_equal(x: float, y: float, tol: float = 1e-3) -> bool:
    """允许 1ms 级误差的浮点相等。"""
    return abs(x - y) <= tol


def slice_frames_by_time(
    frames_dir: str | Path,
    start_sec: float,
    end_sec: float,
    fps: float | None = None,
    key_frame_times: Iterable[str] | None = None,
) -> list[Path]:
    """从抽帧目录中挑出落在 [start_sec, end_sec] 区间的帧路径。

    支持两种命名约定（按 frames_dir 内文件实际情况自动判断）：
    1. ``frame_<index>.jpg`` —— 需要 ``fps`` 才能换算到时间。
    2. ``frame_<seconds.fff>.jpg`` —— 文件名直接是秒数。

    若提供了 ``key_frame_times``，将额外按这些时间戳查找对应帧
    （仍只返回落在 [start_sec, end_sec] 内的）。

    若 ``frames_dir`` 不存在或为空，返回空列表（不抛异常，调用方决定如何处理）。
    """
    d = Path(frames_dir)
    if not d.exists() or not d.is_dir():
        return []

    candidates: list[tuple[float, Path]] = []
    for entry in d.iterdir():
        if not entry.is_file():
            continue
        name = entry.stem
        t: float | None = None
        # 形如 frame_000123 / frame_123 -> index
        m_idx = re.match(r"(?:frame_)?(\d+)$", name)
        if m_idx and fps:
            idx = int(m_idx.group(1))
            t = idx / float(fps)
        # 形如 frame_12.345 / 12.345
        m_sec = re.match(r"(?:frame_)?(\d+(?:\.\d+)?)$", name)
        if t is None and m_sec:
            t = float(m_sec.group(1))
        if t is None:
            continue
        if start_sec - 1e-3 <= t <= end_sec + 1e-3:
            candidates.append((t, entry))

    candidates.sort(key=lambda x: x[0])
    out = [p for _, p in candidates]

    if key_frame_times:
        # 对 key_frame_times 中每个时间，找最近的实际帧
        already = {p.resolve() for p in out}
        all_files: list[tuple[float, Path]] = []
        for entry in d.iterdir():
            if not entry.is_file():
                continue
            name = entry.stem
            m_sec = re.match(r"(?:frame_)?(\d+(?:\.\d+)?)$", name)
            if m_sec:
                all_files.append((float(m_sec.group(1)), entry))
        for kft in key_frame_times:
            try:
                kt = parse_timestamp(kft)
            except ValueError:
                continue
            if not (start_sec - 1e-3 <= kt <= end_sec + 1e-3):
                continue
            if not all_files:
                continue
            _, nearest = min(all_files, key=lambda x: abs(x[0] - kt))
            if nearest.resolve() not in already:
                out.append(nearest)
                already.add(nearest.resolve())

    return out


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在，返回 Path 对象。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    """除零保护。"""
    if den == 0:
        return default
    return num / den


def stat_summary(values: list[float]) -> dict[str, float]:
    """对一组数返回 mean/median/min/max/count。空列表返回全 0。"""
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "count": 0.0}
    sorted_v = sorted(values)
    n = len(sorted_v)
    if n % 2 == 1:
        median = sorted_v[n // 2]
    else:
        median = (sorted_v[n // 2 - 1] + sorted_v[n // 2]) / 2.0
    return {
        "mean": sum(sorted_v) / n,
        "median": float(median),
        "min": float(sorted_v[0]),
        "max": float(sorted_v[-1]),
        "count": float(n),
    }


def env_or(name: str, default: str | None = None) -> str | None:
    """读取环境变量，缺失时返回 default。"""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v


# ---------------------------------------------------------------------------
# 打标 JSON 加载（容错）
# ---------------------------------------------------------------------------

# 一些编辑器/markdown 复制粘贴会引入的非 JSON 合法空白字符。
# 标准 JSON 仅允许 \x20 \t \r \n 作为空白；这里把常见的"看起来像空格"的字符在解析前归一化。
_WHITESPACE_LOOKALIKES = {
    " ": " ",   # NBSP（非断行空格）— 实际样例中出现
    " ": " ",   # FIGURE SPACE
    " ": " ",   # NARROW NO-BREAK SPACE
    "　": " ",   # 全角空格
    "﻿": "",    # BOM（出现在文件中间时直接丢弃）
}


def _normalize_json_whitespace(text: str) -> str:
    """把若干非法但常见的空白字符替换为合法空白。"""
    for bad, good in _WHITESPACE_LOOKALIKES.items():
        if bad in text:
            text = text.replace(bad, good)
    return text


def load_caption_raw(path: str | Path) -> dict:
    """读取打标 JSON，自动归一化非法空白，返回原始 dict。

    用于需要保留 stage3_confidence 等未在 schema 中声明字段的场景。
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    return json.loads(_normalize_json_whitespace(raw))


def load_caption_json(path: str | Path) -> "CaptionOutput":
    """读取并解析为 ``CaptionOutput`` Pydantic 模型。

    - 自动处理 NBSP 等非法空白（来自复制粘贴）。
    - extra="allow"，会保留未在 schema 中声明的字段（如 stage3_confidence）。
    """
    from qc.models import CaptionOutput  # 延迟导入避免模型层依赖工具层

    data = load_caption_raw(path)
    return CaptionOutput.model_validate(data)
