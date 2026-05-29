"""Phase 4 端到端 smoke 入口（同时也是 VSCode 调试入口）。

把 sample.json 跑完整 pipeline，把 report 写到 out/sample_run/。
等同于：
    python -m qc.cli single -c tests/fixtures/sample.json -o out/sample_run

但作为单独脚本可以让 IDE 调试器直接附着到 run_evaluation 内部。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml  # noqa: E402

from qc.models import VideoResource  # noqa: E402
from qc.pipeline import run_evaluation  # noqa: E402
from qc.utils import ensure_dir, load_caption_json  # noqa: E402


def main() -> int:
    cand_path = _REPO_ROOT / "tests" / "fixtures" / "sample.json"
    cfg_path = _REPO_ROOT / "config" / "default.yaml"
    out_dir = _REPO_ROOT / "out" / "sample_run"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cand = load_caption_json(cand_path)
    vr = VideoResource(video_path=cand.video_path)

    report = asyncio.run(run_evaluation(cand, gold=None, video_resource=vr, config=cfg))

    ensure_dir(out_dir)
    (out_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(f"mode       : {report.mode.label}")
    print(f"total score: {report.aggregate.total}")
    print("by_stage:")
    for name, s in report.aggregate.by_stage.items():
        print(f"  - {name:<14} score={s.score} enabled={s.enabled} skipped={s.skipped_reason}")
    print(f"\n报告 → {out_dir / 'report.json'}")
    return 0 if report.structural.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
