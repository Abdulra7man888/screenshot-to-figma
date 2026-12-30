from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
import threading
from pathlib import Path

from PIL import Image

from pipeline_worker.orchestrator import PipelineRunResult

_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "batch_convert.py"


def _load_batch_module():
    spec = importlib.util.spec_from_file_location("batch_convert", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakePipeline:
    def __init__(self, ssim_by_width: dict[int, float]) -> None:
        self.ssim_by_width = ssim_by_width
        self.calls = 0

    def run(self, image_bytes: bytes) -> PipelineRunResult:
        from io import BytesIO

        self.calls += 1
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        ssim = self.ssim_by_width.get(w, 0.98)
        doc = {
            "version": "1.0",
            "canvas": {"width": w, "height": h, "backgroundColor": "#111827"},
            "root": {
                "id": "root",
                "name": "Root Canvas",
                "type": "FRAME",
                "bounds": {"x": 0, "y": 0, "width": w, "height": h},
                "layoutMode": "NONE",
                "fills": [{"type": "SOLID", "color": "#111827"}],
                "children": [],
            },
        }
        return PipelineRunResult(
            ir_doc=doc,
            auto_layout_coverage=100.0,
            final_ssim=ssim,
            final_lpips=round(1.0 - ssim, 4),
            repaired_node_ids=[],
            passes_executed=0,
        )


def test_batch_convert_persists_state_and_auto_resumes(tmp_path: Path) -> None:
    mod = _load_batch_module()
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()

    # Create 4 tiny distinct PNGs
    for idx, (w, color) in enumerate(
        [(64, (20, 30, 40)), (80, (40, 60, 80)), (96, (10, 80, 50)), (112, (70, 20, 90))]
    ):
        Image.new("RGB", (w, 64), color).save(in_dir / f"screen_{idx:02d}.png")

    ssim_map = {64: 0.99, 80: 0.91, 96: 0.96, 112: 0.94}
    fake_pipe = _FakePipeline(ssim_map)

    # First run: process only 2 items (simulating an early stop/interruption)
    summary1 = mod.run_batch(
        in_dir,
        out_dir,
        workers=1,
        limit=2,
        pipeline_factory=lambda: fake_pipe,
    )
    assert summary1["total"] == 4
    assert summary1["done"] == 2
    assert summary1["pending"] == 2
    assert fake_pipe.calls == 2

    # Simulate an interrupted `running` row left in SQLite after SIGINT
    conn = sqlite3.connect(out_dir / "batch_state.sqlite")
    conn.execute("UPDATE batch_jobs SET status = 'running' WHERE filename = 'screen_02.png'")
    conn.commit()
    conn.close()

    # Second run: auto-resumes, skips the 2 done items, recovers `running`, completes remaining 2
    summary2 = mod.run_batch(
        in_dir,
        out_dir,
        workers=1,
        pipeline_factory=lambda: fake_pipe,
    )
    assert summary2["done"] == 4
    assert summary2["pending"] == 0
    assert summary2["failed"] == 0
    assert summary2["processed_this_run"] == 2
    assert fake_pipe.calls == 4  # Did NOT re-run the 2 already-done items

    # Verify artifacts for every screenshot
    for idx in range(4):
        assert (out_dir / f"screen_{idx:02d}.ir.json").exists()
        assert (out_dir / f"screen_{idx:02d}_preview.png").exists()
        assert (out_dir / f"screen_{idx:02d}_diff.png").exists()

    # Verify report.csv is sorted ascending by ssim_score
    with (out_dir / "report.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    scores = [float(r["ssim_score"]) for r in rows]
    assert scores == sorted(scores)
    assert scores[0] == 0.91
    assert scores[-1] == 0.99

    # Verify batch_manifest.json
    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] == 4
    assert len(manifest["items"]) == 4


def test_batch_convert_respects_stop_event(tmp_path: Path) -> None:
    mod = _load_batch_module()
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()
    Image.new("RGB", (64, 64), (15, 25, 35)).save(in_dir / "a.png")

    stop_event = threading.Event()
    stop_event.set()
    fake_pipe = _FakePipeline({})

    summary = mod.run_batch(
        in_dir,
        out_dir,
        workers=1,
        pipeline_factory=lambda: fake_pipe,
        stop_event=stop_event,
    )
    assert summary["done"] == 0
    assert summary["pending"] == 1
    assert fake_pipe.calls == 0
