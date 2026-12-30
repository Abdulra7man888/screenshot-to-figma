#!/usr/bin/env python3
"""
Persistent, resumable batch screenshot-to-Figma IR converter.

Features:
- Scans an input directory for `.png`/`.jpg`/`.jpeg`/`.webp` screenshots.
- Persists job state in `<output_dir>/batch_state.sqlite` with columns:
  `filename, sha256, status, ssim_score, elapsed_sec, error_msg, ir_path`.
- Auto-resumes cleanly after interruption (SIGINT/SIGTERM/crash): skips `done`
  entries with matching SHA-256 and resets interrupted `running` entries to
  `pending`.
- Defaults to `--workers 1` on CPU for memory safety (configurable for GPU).
- Emits per-screenshot artifacts: `<stem>.ir.json`, `<stem>_preview.png`,
  `<stem>_diff.png`, plus `report.csv` (sorted ascending by `ssim_score`) and
  `batch_manifest.json` for Figma Plugin Batch Import.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import signal
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from pipeline_worker.orchestrator import PipelineRunResult, ScreenshotToIRPipeline
from vision_pipeline.runtime import resolve_device
from visual_verifier.renderer import PillowPreviewRenderer

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


@dataclass
class BatchItemResult:
    filename: str
    sha256: str
    status: str
    ssim_score: Optional[float]
    elapsed_sec: float
    error_msg: Optional[str]
    ir_path: Optional[str]


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_images(input_dir: Path, recursive: bool = False) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    images = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    images.sort(key=lambda p: str(p.relative_to(input_dir)).lower())
    return images


def render_diff_image(original: Image.Image, preview: Image.Image) -> Image.Image:
    """Create a 3x-amplified RGB absolute-difference visualization image."""
    orig_rgb = original.convert("RGB")
    prev_rgb = preview.convert("RGB")
    if prev_rgb.size != orig_rgb.size:
        prev_rgb = prev_rgb.resize(orig_rgb.size, Image.Resampling.BILINEAR)
    orig_arr = np.asarray(orig_rgb, dtype=np.int16)
    prev_arr = np.asarray(prev_rgb, dtype=np.int16)
    diff = np.abs(orig_arr - prev_arr)
    amplified = np.clip(diff * 3, 0, 255).astype(np.uint8)
    return Image.fromarray(amplified, mode="RGB")


class BatchStateDB:
    """Thread-safe SQLite persistence layer for resumable batch conversion."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_jobs (
                    filename TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'running', 'done', 'failed')),
                    ssim_score REAL,
                    elapsed_sec REAL,
                    error_msg TEXT,
                    ir_path TEXT
                )
                """
            )
            conn.commit()

    def sync_inputs(
        self,
        items: list[tuple[str, str]],
        retry_failed: bool = False,
    ) -> None:
        """
        Register newly discovered files as `pending`, reset any interrupted
        `running` items to `pending`, and re-queue modified files whose SHA-256
        changed or whose `ir_path` is missing on disk.
        """
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE batch_jobs SET status = 'pending', error_msg = NULL WHERE status = 'running'"
            )
            if retry_failed:
                conn.execute(
                    "UPDATE batch_jobs SET status = 'pending', error_msg = NULL WHERE status = 'failed'"
                )
            for filename, sha256 in items:
                row = conn.execute(
                    "SELECT sha256, status, ir_path FROM batch_jobs WHERE filename = ?",
                    (filename,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO batch_jobs (filename, sha256, status, ssim_score, elapsed_sec, error_msg, ir_path)
                        VALUES (?, ?, 'pending', NULL, NULL, NULL, NULL)
                        """,
                        (filename, sha256),
                    )
                else:
                    existing_ir = row["ir_path"]
                    ir_missing = (
                        row["status"] == "done"
                        and (not existing_ir or not Path(existing_ir).exists())
                    )
                    if row["sha256"] != sha256 or ir_missing:
                        conn.execute(
                            """
                            UPDATE batch_jobs
                            SET sha256 = ?, status = 'pending', ssim_score = NULL,
                                elapsed_sec = NULL, error_msg = NULL, ir_path = NULL
                            WHERE filename = ?
                            """,
                            (sha256, filename),
                        )
            conn.commit()

    def get_pending(self, limit: Optional[int] = None) -> list[tuple[str, str]]:
        with self._lock, self._connect() as conn:
            query = "SELECT filename, sha256 FROM batch_jobs WHERE status = 'pending' ORDER BY filename ASC"
            if limit is not None and limit > 0:
                query += f" LIMIT {int(limit)}"
            rows = conn.execute(query).fetchall()
            return [(str(r["filename"]), str(r["sha256"])) for r in rows]

    def mark_running(self, filename: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE batch_jobs SET status = 'running', error_msg = NULL WHERE filename = ?",
                (filename,),
            )
            conn.commit()

    def mark_done(
        self,
        filename: str,
        ssim_score: float,
        elapsed_sec: float,
        ir_path: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE batch_jobs
                SET status = 'done', ssim_score = ?, elapsed_sec = ?, error_msg = NULL, ir_path = ?
                WHERE filename = ?
                """,
                (round(float(ssim_score), 4), round(float(elapsed_sec), 3), ir_path, filename),
            )
            conn.commit()

    def mark_failed(
        self,
        filename: str,
        elapsed_sec: float,
        error_msg: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE batch_jobs
                SET status = 'failed', elapsed_sec = ?, error_msg = ?
                WHERE filename = ?
                """,
                (round(float(elapsed_sec), 3), error_msg[:2000], filename),
            )
            conn.commit()

    def reset_to_pending(self, filename: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE batch_jobs SET status = 'pending' WHERE filename = ? AND status = 'running'",
                (filename,),
            )
            conn.commit()

    def fetch_all_rows(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT filename, sha256, status, ssim_score, elapsed_sec, error_msg, ir_path
                FROM batch_jobs
                ORDER BY
                    CASE WHEN ssim_score IS NULL THEN 1 ELSE 0 END ASC,
                    ssim_score ASC,
                    filename ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]


def write_report_and_manifest(
    db: BatchStateDB,
    input_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """
    Write `report.csv` (sorted ascending by `ssim_score`) and
    `batch_manifest.json` (for Figma Plugin Batch Import).
    """
    rows = db.fetch_all_rows()
    report_path = output_dir / "report.csv"
    fieldnames = [
        "filename",
        "sha256",
        "status",
        "ssim_score",
        "elapsed_sec",
        "error_msg",
        "ir_path",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    manifest_items: list[dict[str, Any]] = []
    for row in rows:
        if row["status"] != "done" or not row["ir_path"]:
            continue
        rel_name = str(row["filename"])
        stem = Path(rel_name).stem
        manifest_items.append(
            {
                "filename": rel_name,
                "stem": stem,
                "sha256": row["sha256"],
                "ssim_score": row["ssim_score"],
                "elapsed_sec": row["elapsed_sec"],
                "ir_path": row["ir_path"],
                "source_path": str((input_dir / rel_name).resolve()),
                "preview_path": str((output_dir / f"{stem}_preview.png").resolve()),
                "diff_path": str((output_dir / f"{stem}_diff.png").resolve()),
            }
        )

    manifest_path = output_dir / "batch_manifest.json"
    manifest_payload = {
        "version": "1.0",
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "total": len(rows),
        "completed": len(manifest_items),
        "items": manifest_items,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report_path, manifest_path


def _safe_stem(rel_filename: str) -> str:
    p = Path(rel_filename)
    if len(p.parts) <= 1:
        return p.stem
    parent_prefix = "__".join(p.parent.parts)
    return f"{parent_prefix}__{p.stem}"


def run_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    workers: int = 1,
    recursive: bool = False,
    retry_failed: bool = False,
    limit: Optional[int] = None,
    max_repair_passes: int = 3,
    mode: str = "deterministic",
    pipeline_factory: Optional[Callable[[], ScreenshotToIRPipeline]] = None,
    stop_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """
    Execute the resumable batch conversion over `input_dir` -> `output_dir`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    db = BatchStateDB(output_dir / "batch_state.sqlite")
    images = discover_images(input_dir, recursive=recursive)

    discovered: list[tuple[str, str]] = []
    for img_path in images:
        rel = img_path.relative_to(input_dir).as_posix()
        discovered.append((rel, compute_sha256(img_path)))

    db.sync_inputs(discovered, retry_failed=retry_failed)
    pending = db.get_pending(limit=limit)

    local_stop = stop_event or threading.Event()
    renderer = PillowPreviewRenderer()
    thread_local = threading.local()

    def get_pipeline() -> ScreenshotToIRPipeline:
        pipe = getattr(thread_local, "pipeline", None)
        if pipe is None:
            if pipeline_factory is not None:
                pipe = pipeline_factory()
            else:
                pipe = ScreenshotToIRPipeline(max_repair_passes=max_repair_passes)
            thread_local.pipeline = pipe
        return pipe

    def process_one(rel_filename: str, sha256: str) -> BatchItemResult:
        if local_stop.is_set():
            return BatchItemResult(
                filename=rel_filename,
                sha256=sha256,
                status="pending",
                ssim_score=None,
                elapsed_sec=0.0,
                error_msg=None,
                ir_path=None,
            )

        db.mark_running(rel_filename)
        t0 = time.perf_counter()
        src_path = input_dir / rel_filename
        stem = _safe_stem(rel_filename)
        ir_path = output_dir / f"{stem}.ir.json"
        preview_path = output_dir / f"{stem}_preview.png"
        diff_path = output_dir / f"{stem}_diff.png"

        try:
            image_bytes = src_path.read_bytes()
            pipeline = get_pipeline()
            try:
                result: PipelineRunResult = pipeline.run(image_bytes, mode=mode)
            except TypeError:
                result = pipeline.run(image_bytes)

            ir_path.write_text(
                json.dumps(result.ir_doc, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            orig_img = Image.open(BytesIO(image_bytes)).convert("RGB")
            preview_img = renderer.render(result.ir_doc, original_image=orig_img)
            preview_img.save(preview_path, format="PNG")
            diff_img = render_diff_image(orig_img, preview_img)
            diff_img.save(diff_path, format="PNG")

            elapsed = time.perf_counter() - t0
            db.mark_done(
                rel_filename,
                ssim_score=result.final_ssim,
                elapsed_sec=elapsed,
                ir_path=str(ir_path.resolve()),
            )
            return BatchItemResult(
                filename=rel_filename,
                sha256=sha256,
                status="done",
                ssim_score=result.final_ssim,
                elapsed_sec=elapsed,
                error_msg=None,
                ir_path=str(ir_path.resolve()),
            )
        except KeyboardInterrupt:
            db.reset_to_pending(rel_filename)
            local_stop.set()
            raise
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            err = f"{type(exc).__name__}: {exc}"
            db.mark_failed(rel_filename, elapsed_sec=elapsed, error_msg=err)
            return BatchItemResult(
                filename=rel_filename,
                sha256=sha256,
                status="failed",
                ssim_score=None,
                elapsed_sec=elapsed,
                error_msg=err,
                ir_path=None,
            )

    processed_results: list[BatchItemResult] = []
    worker_count = max(1, int(workers))

    if worker_count == 1:
        for rel_filename, sha256 in pending:
            if local_stop.is_set():
                break
            res = process_one(rel_filename, sha256)
            processed_results.append(res)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_map = {
                pool.submit(process_one, rel_filename, sha256): rel_filename
                for rel_filename, sha256 in pending
            }
            for fut in concurrent.futures.as_completed(future_map):
                if local_stop.is_set():
                    for pending_fut in future_map:
                        pending_fut.cancel()
                    break
                processed_results.append(fut.result())

    report_path, manifest_path = write_report_and_manifest(db, input_dir, output_dir)
    all_rows = db.fetch_all_rows()
    done_rows = [r for r in all_rows if r["status"] == "done"]
    failed_rows = [r for r in all_rows if r["status"] == "failed"]
    pending_rows = [r for r in all_rows if r["status"] == "pending"]
    ssim_vals = [float(r["ssim_score"]) for r in done_rows if r["ssim_score"] is not None]
    mean_ssim = round(sum(ssim_vals) / len(ssim_vals), 4) if ssim_vals else 0.0

    return {
        "total": len(all_rows),
        "done": len(done_rows),
        "failed": len(failed_rows),
        "pending": len(pending_rows),
        "processed_this_run": len(processed_results),
        "mean_ssim": mean_ssim,
        "report_csv": str(report_path),
        "manifest_json": str(manifest_path),
        "db_path": str(db.db_path),
    }


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable local batch screenshot-to-Figma IR converter."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing input screenshots (.png, .jpg, .jpeg, .webp).",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for IR JSON, previews, diffs, SQLite state, and report.csv.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent workers (default: 1 for CPU RAM safety).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories of input_dir.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-queue previously failed screenshots.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of pending screenshots to convert in this run.",
    )
    parser.add_argument(
        "--max-repair-passes",
        type=int,
        default=3,
        help="Maximum render-and-refine passes per screenshot (default: 3).",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "hybrid"),
        default="deterministic",
        help="Conversion engine mode: 'deterministic' (math only, no AI) or 'hybrid' (math + AI assist, beta).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    runtime = resolve_device()
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(
            f"\n[batch_convert] Received signal {signum}; finishing current item and saving state...",
            file=sys.stderr,
        )
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    print(
        f"[batch_convert] device={runtime.torch_device} "
        f"workers={args.workers} input={args.input_dir} output={args.output_dir}"
    )
    summary = run_batch(
        args.input_dir,
        args.output_dir,
        workers=args.workers,
        recursive=args.recursive,
        retry_failed=args.retry_failed,
        limit=args.limit,
        max_repair_passes=args.max_repair_passes,
        mode=args.mode,
        stop_event=stop_event,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
