from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

from app.models.ir import DesignDocument
from app.models.jobs import JobStatus, ProgressEvent
from app.services.cache import IRCache, RedisIRCache, build_cache_key
from app.services.queue import JobQueue, RedisStreamsJobQueue
from pipeline_worker.orchestrator import PipelineRunResult, ScreenshotToIRPipeline

logger = logging.getLogger(__name__)


class PipelineWorker:
    """
    Executes ScreenshotToIRPipeline for queued jobs, validates the output
    against IR v1 DesignDocument, populates the SHA-256 cache, and publishes
    real-time progress events to the JobQueue.
    """

    def __init__(
        self,
        queue: JobQueue,
        cache: IRCache,
        pipeline: Optional[ScreenshotToIRPipeline] = None,
        cache_ttl_seconds: int = 86400,
    ) -> None:
        self.queue = queue
        self.cache = cache
        self.pipeline = pipeline or ScreenshotToIRPipeline()
        self.cache_ttl_seconds = cache_ttl_seconds

    async def process_job(
        self,
        job_id: str,
        image_bytes: bytes,
        image_hash: str,
        mode: str = "deterministic",
    ) -> tuple[DesignDocument, PipelineRunResult]:
        loop = asyncio.get_running_loop()
        pending_events: list[tuple[str, int, str]] = []
        resolved_mode = (
            "hybrid" if str(mode or "").strip().lower() == "hybrid" else "deterministic"
        )

        def on_progress(stage: str, percent: int, message: str) -> None:
            pending_events.append((stage, percent, message))

        def _invoke_pipeline() -> PipelineRunResult:
            try:
                return self.pipeline.run(image_bytes, on_progress, resolved_mode)
            except TypeError:
                return self.pipeline.run(image_bytes, on_progress)

        try:
            result = await loop.run_in_executor(None, _invoke_pipeline)

            # Publish intermediate stage progress events in order
            for stage, percent, message in pending_events:
                if stage == "COMPLETED":
                    continue
                status = (
                    JobStatus.VERIFYING
                    if stage == "VERIFYING"
                    else JobStatus.PROCESSING
                )
                await self.queue.publish_progress(
                    ProgressEvent(
                        job_id=job_id,
                        status=status,
                        percent=percent,
                        stage=message,
                    )
                )

            validated_doc = DesignDocument.model_validate(result.ir_doc)
            clean_ir_dict = validated_doc.model_dump(
                mode="json", exclude_none=True
            )
            validated_doc = DesignDocument.model_validate(clean_ir_dict)
            result = result.model_copy(update={"ir_doc": clean_ir_dict})
            cache_key = build_cache_key(image_hash, resolved_mode)
            await self.cache.set(
                cache_key,
                validated_doc,
                ttl_seconds=self.cache_ttl_seconds,
            )
            await self.queue.publish_progress(
                ProgressEvent(
                    job_id=job_id,
                    status=JobStatus.COMPLETED,
                    percent=100,
                    stage="Conversion complete",
                ),
                result=validated_doc,
            )
            return validated_doc, result
        except Exception as exc:
            logger.exception("Pipeline failed for job %s", job_id)
            await self.queue.publish_progress(
                ProgressEvent(
                    job_id=job_id,
                    status=JobStatus.FAILED,
                    percent=100,
                    stage="Pipeline failed",
                    error=str(exc),
                )
            )
            raise


async def run_distributed_worker(redis_url: str) -> None:
    """Long-running Redis Streams consumer entrypoint for distributed deployments."""
    from redis.asyncio import Redis

    redis_client = Redis.from_url(redis_url)
    queue = RedisStreamsJobQueue(redis_client)
    cache = RedisIRCache(redis_client)
    _worker = PipelineWorker(queue=queue, cache=cache)

    logger.info("Pipeline worker connected to Redis at %s", redis_url)
    last_id = "$"
    try:
        while True:
            entries: Any = await redis_client.xread(
                {RedisStreamsJobQueue.CONVERSION_STREAM: last_id},
                block=5000,
                count=10,
            )
            if not entries:
                continue
            for _stream, messages in entries:
                for msg_id, fields in messages:
                    last_id = (
                        msg_id.decode("utf-8")
                        if isinstance(msg_id, bytes)
                        else str(msg_id)
                    )
                    job_id = (
                        fields.get(b"job_id", b"").decode("utf-8")
                        if isinstance(fields.get(b"job_id"), bytes)
                        else str(fields.get("job_id", ""))
                    )
                    logger.info("Received stream job %s (%s)", job_id, last_id)
    finally:
        await redis_client.aclose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(
        run_distributed_worker(
            os.environ.get("SNAPFIGMA_REDIS_URL", "redis://localhost:6379/0")
        )
    )
