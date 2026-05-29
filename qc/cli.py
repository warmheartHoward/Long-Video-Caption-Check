"""qc-eval 命令行入口。

子命令：
- single ：跑一份候选打标，输出 report.json + 各阶段单独 json。
- batch  ：对目录下所有 .json 批量评估。
- node   ：单节点调试，仅运行某一个 stage。

执行示例：
    qc-eval single --candidate tests/fixtures/sample.json --output out/run1
    qc-eval single --candidate cand.json --gold gold.json --output out/run2
    qc-eval node structural --candidate cand.json
    qc-eval node temporal --candidate cand.json
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from qc.models import VideoResource
from qc.nodes.structural import run_structural, summarize_violations
from qc.nodes.temporal import run_temporal
from qc.pipeline import run_evaluation
from qc.utils import ensure_dir, load_caption_json

app = typer.Typer(help="长视频打标质检 pipeline。", no_args_is_help=True)
node_app = typer.Typer(help="单节点调试入口。", no_args_is_help=True)
app.add_typer(node_app, name="node")

console = Console()

# 仓库内 default.yaml 位置。CLI 默认加载它；可通过 --config 覆盖。
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG = _REPO_ROOT / "config" / "default.yaml"


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def _load_config(path: Optional[Path]) -> dict:
    p = path or _DEFAULT_CONFIG
    if not p.exists():
        console.print(f"[yellow]config 文件不存在：{p}；使用空配置。[/yellow]")
        return {}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# 报告渲染
# ---------------------------------------------------------------------------


def _print_per_stage_table(by_stage: dict) -> None:
    """渲染 per-stage 视图。"""
    table = Table(title="各阶段得分（per-stage view）", show_header=True, header_style="bold cyan")
    table.add_column("stage")
    table.add_column("enabled")
    table.add_column("score", justify="right")
    table.add_column("passed")
    table.add_column("failures", justify="right")
    table.add_column("note")
    for name, s in by_stage.items():
        score_str = f"{s.score:.3f}" if s.score is not None else "—"
        passed_str = (
            "[green]PASS[/green]" if s.passed is True
            else ("[red]FAIL[/red]" if s.passed is False else "—")
        )
        enabled_str = "yes" if s.enabled else "no"
        table.add_row(
            name, enabled_str, score_str, passed_str,
            str(s.failure_count), s.skipped_reason or "",
        )
    console.print(table)


def _write_report(report, out_dir: Path, *, per_stage_json: bool) -> None:
    ensure_dir(out_dir)
    main_path = out_dir / "report.json"
    with main_path.open("w", encoding="utf-8") as f:
        f.write(report.model_dump_json(indent=2))
    console.print(f"[green]主报告 → {main_path}[/green]")

    if per_stage_json:
        per_dir = ensure_dir(out_dir / "stages")
        slices = {
            "structural": report.structural,
            "temporal": report.temporal,
            "factual": report.factual,
            "causal": report.causal,
            "narrative": report.narrative,
            "cross_chapter": report.cross_chapter,
            "entity": report.entity,
            "aggregate": report.aggregate,
        }
        for name, obj in slices.items():
            p = per_dir / f"{name}.json"
            with p.open("w", encoding="utf-8") as f:
                f.write(obj.model_dump_json(indent=2))
        console.print(f"[green]各阶段子报告 → {per_dir}[/green]")


# ---------------------------------------------------------------------------
# single
# ---------------------------------------------------------------------------


@app.command()
def single(
    candidate: Path = typer.Option(..., "--candidate", "-c", help="候选打标 JSON 路径"),
    gold: Optional[Path] = typer.Option(None, "--gold", "-g", help="可选：gold 打标 JSON 路径"),
    video: Optional[Path] = typer.Option(None, "--video", "-v", help="可选：视频或抽帧目录路径"),
    output: Path = typer.Option(Path("out/run"), "--output", "-o", help="输出目录"),
    config: Optional[Path] = typer.Option(None, "--config", help="覆写 config 路径"),
):
    """单份候选打标的完整评估。"""
    cfg = _load_config(config)

    console.rule("加载输入")
    cand = load_caption_json(candidate)
    gold_obj = load_caption_json(gold) if gold else None
    vr = VideoResource(video_path=str(video) if video else cand.video_path)

    console.rule("运行评估管线")
    report = asyncio.run(run_evaluation(cand, gold_obj, vr, cfg))

    console.rule("结果")
    mode_color = "yellow" if not report.mode.has_gold else "green"
    console.print(f"模式：[bold {mode_color}]{report.mode.label}[/bold {mode_color}]")
    if report.aggregate.total is not None:
        console.print(f"总分：[bold]{report.aggregate.total:.3f}[/bold]")
    if report.aggregate.diagnosis:
        console.print(f"诊断：{report.aggregate.diagnosis}")

    if cfg.get("report", {}).get("per_stage_view", True):
        _print_per_stage_table(report.aggregate.by_stage)

    # 简明列出 structural 违规
    if report.structural.violations:
        counts = summarize_violations(report.structural.violations)
        console.print("[bold red]结构违规汇总：[/bold red]", counts)

    _write_report(
        report,
        Path(output),
        per_stage_json=cfg.get("report", {}).get("per_stage_json", True),
    )

    # 退出码：结构有违规返回 1，便于 CI 拦截
    raise typer.Exit(0 if report.structural.passed else 1)


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------


@app.command()
def batch(
    input_dir: Path = typer.Option(..., "--input-dir", "-i", help="候选 JSON 所在目录"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="输出根目录"),
    gold_dir: Optional[Path] = typer.Option(None, "--gold-dir", help="可选：gold 目录（按同名匹配）"),
    config: Optional[Path] = typer.Option(None, "--config", help="覆写 config 路径"),
):
    """批量评估目录下所有 .json。"""
    cfg = _load_config(config)
    files = sorted(input_dir.glob("*.json"))
    if not files:
        console.print(f"[yellow]目录中无 .json 文件：{input_dir}[/yellow]")
        raise typer.Exit(2)

    n_pass = 0
    for fp in files:
        console.rule(f"{fp.name}")
        cand = load_caption_json(fp)
        gold_path = gold_dir / fp.name if gold_dir else None
        gold_obj = load_caption_json(gold_path) if gold_path and gold_path.exists() else None
        vr = VideoResource(video_path=cand.video_path)
        report = asyncio.run(run_evaluation(cand, gold_obj, vr, cfg))
        sub = output_dir / fp.stem
        _write_report(report, sub, per_stage_json=cfg.get("report", {}).get("per_stage_json", True))
        if report.structural.passed:
            n_pass += 1
        else:
            console.print(f"[red]{fp.name} 结构违规 {len(report.structural.violations)} 条[/red]")

    console.print(f"\n批量完成：{n_pass}/{len(files)} 通过结构校验")


# ---------------------------------------------------------------------------
# node 子命令
# ---------------------------------------------------------------------------


@node_app.command("structural")
def node_structural(
    candidate: Path = typer.Option(..., "--candidate", "-c"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="可选：把结果写到该 json"),
):
    """只运行 Stage 1 结构校验。"""
    cand = load_caption_json(candidate)
    res = run_structural(cand)
    if res.passed:
        console.print("[bold green]结构校验：PASS[/bold green] —— 0 violations")
    else:
        console.print(f"[bold red]结构校验：FAIL[/bold red] —— {len(res.violations)} violations")
        for v in res.violations[:30]:
            console.print(f"  [{v.level}] {v.type} @ {v.location} :: {v.message}")
    if output:
        ensure_dir(output.parent)
        output.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]结果 → {output}[/green]")
    raise typer.Exit(0 if res.passed else 1)


@node_app.command("temporal")
def node_temporal(
    candidate: Path = typer.Option(..., "--candidate", "-c"),
    gold: Optional[Path] = typer.Option(None, "--gold", "-g"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """只运行 Stage 2a 时序自洽（Part A 必算；Part B 仅在有 gold 时算）。"""
    cfg = _load_config(config)
    t_cfg = cfg.get("temporal", {}) or {}
    cand = load_caption_json(candidate)
    gold_obj = load_caption_json(gold) if gold else None
    tm = run_temporal(
        cand,
        gold=gold_obj,
        micro_thresh=t_cfg.get("micro_segmentation_threshold_sec", 3.0),
        long_thresh=t_cfg.get("long_event_threshold_sec", 60.0),
    )
    console.print(json.dumps(tm.model_dump(), ensure_ascii=False, indent=2))
    if output:
        ensure_dir(output.parent)
        output.write_text(tm.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]结果 → {output}[/green]")


if __name__ == "__main__":
    app()
