"""Phase 1+2 端到端 debug 脚本（无 LLM 调用，不联网）。

用途：
- 直接对 tests/fixtures/sample.json 跑一遍，肉眼检查 Phase 1（加载/时间戳）
  与 Phase 2（结构校验）是否表现合理。
- 可以作为 VSCode 调试入口，方便在 run_structural / parse_timestamp 内部打断点。

运行方式：
    python scripts/debug_phase2.py
    python scripts/debug_phase2.py --candidate path/to/other.json
    python scripts/debug_phase2.py --break-it  # 故意劣化一个字段，演示违规如何上报
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证脚本既能在仓库根目录直接运行，也能在 IDE 中"以当前文件运行"
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from qc.models import CaptionOutput  # noqa: E402
from qc.nodes.structural import run_structural, summarize_violations  # noqa: E402
from qc.utils import format_timestamp, load_caption_json, parse_timestamp, stat_summary  # noqa: E402


console = Console()


def _print_overview(co: CaptionOutput) -> None:
    n_events = sum(len(ch.events) for ch in co.chapters)
    durations: list[float] = []
    for ch in co.chapters:
        for ev in ch.events:
            try:
                durations.append(parse_timestamp(ev.end_time) - parse_timestamp(ev.start_time))
            except Exception:
                pass
    total_dur = (
        parse_timestamp(co.chapters[-1].end_time) - parse_timestamp(co.chapters[0].start_time)
        if co.chapters
        else 0.0
    )
    s = stat_summary(durations)

    table = Table(title="样例打标 — 总览", show_header=True, header_style="bold cyan")
    table.add_column("项目")
    table.add_column("值")
    table.add_row("video_path", co.video_path or "(空)")
    table.add_row("chapters", str(len(co.chapters)))
    table.add_row("events", str(n_events))
    table.add_row("total_duration", f"{total_dur:.3f}s ({format_timestamp(total_dur)})")
    table.add_row("event_duration mean / median", f"{s['mean']:.2f}s / {s['median']:.2f}s")
    table.add_row("event_duration min / max", f"{s['min']:.2f}s / {s['max']:.2f}s")
    console.print(table)


def _print_chapter_breakdown(co: CaptionOutput) -> None:
    table = Table(title="按章节明细", show_header=True, header_style="bold cyan")
    table.add_column("chapter_id")
    table.add_column("title")
    table.add_column("start → end")
    table.add_column("dur")
    table.add_column("n_events")
    for ch in co.chapters:
        s = parse_timestamp(ch.start_time)
        e = parse_timestamp(ch.end_time)
        table.add_row(
            ch.chapter_id,
            (ch.title or "")[:30],
            f"{ch.start_time} → {ch.end_time}",
            f"{e - s:.2f}s",
            str(len(ch.events)),
        )
    console.print(table)


def _print_structural_result(res) -> None:
    if res.passed:
        console.print("[bold green]结构校验：PASS[/bold green] —— 0 violations")
        return

    console.print(f"[bold red]结构校验：FAIL[/bold red] —— {len(res.violations)} violations")

    # 按 type 汇总
    counts = summarize_violations(res.violations)
    table = Table(title="违规类型汇总", show_header=True, header_style="bold yellow")
    table.add_column("type")
    table.add_column("count", justify="right")
    for t, c in sorted(counts.items(), key=lambda x: -x[1]):
        table.add_row(t, str(c))
    console.print(table)

    # 列出前 15 条详情
    table = Table(title="违规明细（最多 15 条）", show_header=True, header_style="bold yellow")
    table.add_column("level")
    table.add_column("type")
    table.add_column("location")
    table.add_column("message")
    for v in res.violations[:15]:
        loc = " / ".join(f"{k}={v}" for k, v in v.location.items()) or "-"
        table.add_row(v.level, v.type, loc, v.message)
    console.print(table)


def _maybe_break_it(co: CaptionOutput) -> None:
    """演示用：故意劣化一个字段，让结构校验报错。"""
    if not co.chapters or not co.chapters[0].events:
        return
    ev = co.chapters[0].events[0]
    console.print(
        f"[bold magenta]--break-it[/bold magenta]：把 {ev.event_id} 的 step1 清空 + "
        "key_frame_times 改成超界值"
    )
    ev.step1_objective_visual = ""
    ev.key_frame_times = ["[99:99:99.999]", "[00:00:00.000]"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--candidate",
        default=str(_REPO_ROOT / "tests" / "fixtures" / "sample.json"),
        help="候选打标 JSON 路径（默认用 tests/fixtures/sample.json）",
    )
    p.add_argument(
        "--break-it",
        action="store_true",
        help="故意劣化一个 event 字段，演示违规如何上报",
    )
    args = p.parse_args()

    path = Path(args.candidate)
    if not path.exists():
        console.print(f"[red]找不到文件：{path}[/red]")
        return 2

    console.rule(f"加载 {path.name}")
    co = load_caption_json(path)
    _print_overview(co)
    _print_chapter_breakdown(co)

    if args.break_it:
        _maybe_break_it(co)

    console.rule("Stage 1 — 结构校验")
    res = run_structural(co)
    _print_structural_result(res)

    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
