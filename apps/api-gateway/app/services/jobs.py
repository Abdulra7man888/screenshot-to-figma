from __future__ import annotations

import logging
from typing import Any, Optional

from app.services.cache import IRCache
from app.services.queue import JobQueue

logger = logging.getLogger(__name__)


class LocalPipelineRunner:
    """
    Runs the full ScreenshotToIRPipeline in-process as a FastAPI background task
    when PIPELINE_MODE=local. Lazily imports `pipeline_worker` so api-gateway
    remains independently runnable and testable without heavy ML dependencies.
    """

    def __init__(
        self,
        queue: JobQueue,
        cache: IRCache,
        cache_ttl_seconds: int = 86400,
        pipeline: Optional[Any] = None,
    ) -> None:
        self.queue = queue
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self._pipeline = pipeline

    async def run(
        self,
        job_id: str,
        image_bytes: bytes,
        image_hash: str,
        mode: str = "deterministic",
    ) -> None:
        try:
            from pipeline_worker.worker import PipelineWorker
        except ImportError:
            logger.warning(
                "pipeline-worker package is not installed; job %s remains QUEUED.",
                job_id,
            )
            return

        worker = PipelineWorker(
            queue=self.queue,
            cache=self.cache,
            pipeline=self._pipeline,
            cache_ttl_seconds=self.cache_ttl_seconds,
        )
        await worker.process_job(
            job_id=job_id,
            image_bytes=image_bytes,
            image_hash=image_hash,
            mode=mode,
        )
