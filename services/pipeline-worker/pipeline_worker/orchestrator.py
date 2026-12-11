from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

from pydantic import BaseModel, Field

from layout_solver.compiler import IRCompiler, compute_auto_layout_coverage
from layout_solver.vlm_grouper import HeuristicSemanticGrouper, SemanticGrouper
from vision_pipeline.pipeline import VisionPipeline
from visual_verifier.repair import VisualVerifier

ProgressCallback = Callable[[str, int, str], None]


class PipelineRunResult(BaseModel):
    ir_doc: dict[str, Any]
    auto_layout_coverage: float = Field(ge=0.0, le=100.0)
    final_ssim: float = Field(ge=0.0, le=1.0)
    final_lpips: float = Field(ge=0.0, le=1.0)
    repaired_node_ids: list[str] = Field(default_factory=list)
    passes_executed: int = Field(ge=0)


class ScreenshotToIRPipeline:
    """
    End-to-end 3-stage screenshot-to-Figma IR pipeline:
      1. Vision & OCR extraction (`vision_pipeline`)
      2. Semantic grouping + deterministic Auto Layout solver (`layout_solver`)
      3. Visual verification & bounded subtree repair (`visual_verifier`)
    """

    def __init__(
        self,
        vision_pipeline: Optional[VisionPipeline] = None,
        semantic_grouper: Optional[SemanticGrouper] = None,
        ir_compiler: Optional[IRCompiler] = None,
        visual_verifier: Optional[VisualVerifier] = None,
        max_repair_passes: int = 1,
    ) -> None:
        self.vision_pipeline = vision_pipeline or VisionPipeline()
        self.semantic_grouper = semantic_grouper or HeuristicSemanticGrouper()
        self.ir_compiler = ir_compiler or IRCompiler()
        self.visual_verifier = visual_verifier or VisualVerifier()
        self.max_repair_passes = max_repair_passes

    def run(
        self,
        image_bytes: bytes,
        on_progress: Optional[ProgressCallback] = None,
    ) -> PipelineRunResult:
        def emit(stage: str, percent: int, message: str) -> None:
            if on_progress is not None:
                on_progress(stage, percent, message)

        # Stage 1: Vision & OCR extraction
        emit("PROCESSING", 20, "Running vision & OCR extraction")
        extraction = self.vision_pipeline.extract(image_bytes)

        # Stage 2: Semantic grouping + deterministic Auto Layout solver
        emit("PROCESSING", 60, "Solving semantic grouping & Auto Layout")
        semantics = self.semantic_grouper.group(extraction, image_bytes)
        compiled = self.ir_compiler.compile_with_metrics(extraction, semantics)

        # Stage 3: Visual verification & bounded subtree repair (max 1 pass)
        emit("VERIFYING", 90, "Running visual verification & bounded repair")
        verification = self.visual_verifier.verify_and_repair(
            image_bytes,
            compiled.document,
            max_passes=self.max_repair_passes,
        )

        coverage, _, _ = compute_auto_layout_coverage(verification.ir_doc)
        emit("COMPLETED", 100, "Conversion complete")

        return PipelineRunResult(
            ir_doc=verification.ir_doc,
            auto_layout_coverage=coverage,
            final_ssim=verification.final_ssim,
            final_lpips=verification.final_lpips,
            repaired_node_ids=verification.repaired_node_ids,
            passes_executed=verification.passes_executed,
        )
